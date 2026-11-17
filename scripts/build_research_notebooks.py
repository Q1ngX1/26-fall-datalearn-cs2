"""Author the two paper-style notebooks from version-controlled prose and code."""
from pathlib import Path
from textwrap import dedent
import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]


def markdown(text):
    return nbf.v4.new_markdown_cell(dedent(text).strip())


def code(text, hidden=False):
    cell = nbf.v4.new_code_cell(dedent(text).strip())
    if hidden: cell.metadata["tags"] = ["hide-input"]
    return cell


SETUP = '''
from pathlib import Path
import sys, os
for candidate in [Path.cwd(), *Path.cwd().parents]:
    if (candidate / "data/prepared/feature_snapshots.csv").is_file():
        ROOT = candidate
        break
else:
    raise FileNotFoundError("Run this notebook inside a complete project checkout.")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
from IPython.display import display, Markdown, Image
TABLE_NUMBER = 0
def show(table, columns=None, rows=None, precision=3):
    global TABLE_NUMBER
    TABLE_NUMBER += 1
    frame = table if columns is None else table[columns]
    if rows is not None:
        frame = frame.head(rows)
    styled = frame.style.set_uuid(f"cs2_{TABLE_NUMBER:02d}").format(precision=precision, na_rep="—").hide(axis="index")
    display(styled)
def figure(path):
    display(Image(filename=str(path), width=1100))
'''


def eda_notebook():
    cells = [markdown(r'''
        # Competitive structure and player performance in Tier 1 Counter-Strike 2
        ### An exploratory study of series, maps, roles and recent player profiles

        Rain · Ellie · William · Bryan

        This is an executable research report. The text states the estimands and assumptions; the cells regenerate the tables, figures and findings from the committed inputs. Run all cells with the analysis environment described in the repository README. No GPU or cloud account is required.
    '''), code(SETUP, True), code('''
        from src.eda_analysis import run_eda
        BOOTSTRAP_REPLICATES = 2000
        RANDOM_SEED = 20261116
        analysis = run_eda(ROOT, replicates=BOOTSTRAP_REPLICATES, seed=RANDOM_SEED)
        tables, results, figures = analysis["tables"], analysis["summary"], analysis["figures"]
    ''', True), code('''
        b, ot = results["bo3"], results["ot"]
        display(Markdown(f"""
        ## Abstract

        We examine the competitive structure of professional CS2 using a selected Tier 1 development sample of **{results['maps']:,} maps**, **{results['map_observed_series']:,} map-observed series** and **{results['player_maps']:,} player-map records** before July 2026. The study covers BO3 length, map margins and overtime, map occurrence, retrospective role groups, recent player profiles, broad tournament stages, label diversity and opposing same-role performances. Sweeps account for **{1-b['full_share']:.1%}** of {b['eligible']:,} eligible BO3s. Across all development maps, **{ot['share']:.1%}** reach overtime, and **{ot['first_block_share']:.1%}** of overtime maps finish in the first overtime block. We use cluster-aware uncertainty and distinguish observed differences from causal claims. Several questions remain limited by annotation quality: roles are team-period scouting estimates, all overall stage reviews remain provisional, and veto and elapsed-time data are absent. In the fixed-exposure diversity sample, only {results['diversity'].get('players_with_multiple_labels', 0)} player shows multiple duty labels, leaving the proposed flexibility hypothesis weakly identified. The report therefore presents both results and explicit limits on what the current data can answer.
        """))
    ''', True), markdown(r'''
        ## 1. Overview

        Our project has two parts. This notebook is Part I: understanding what is in the data and checking the questions that motivated the project. Part II is a separate probability-model notebook. Keeping them separate lets us study same-map statistics here while requiring strictly earlier information for prediction there.

        A close series and a close map are different things. A 2–0 series can contain two narrow maps, and an overtime map can finish with a margin of several rounds. We therefore start with series length, then examine map scores and overtime separately. Player analyses ask further questions about how contributions differ across recorded duties and circumstances.

        The unit of analysis changes with the question. BO3 summaries use one row per series. Map analyses use one row per played map. Role comparisons use player-map records. Recent profiles and the diversity comparison aggregate to the player. These denominators are part of the definition of each result.
    '''), code('show(tables["readiness"], ["question", "topic", "readiness", "limitation"])', True), markdown(r'''
        ## 2. Data, cleaning and study population

        ### 2.1 Sources and release controls

        The competition source is Kaggle's *Counter-Strike Pro Matches*. The project uses Tier 1 CS2, with William's `wanted` selection defining membership. Bryan's cleaned/aligned competition tables supply repaired map names, scores, formats and canonical team IDs. The frozen feature release supplies the linked player-map records and pre-series historical measurements. Ellie's lookup tables add event-stage and recorded-pool metadata.

        The analysis loader checks map-key equality between the latest aligned table and the prepared release, verifies map names and repaired scores, checks the canonical win label after team reversal, rejects duplicate player-map identities and requires ten identity slots per map. The original source tables and prediction release are left intact. Every input's SHA-256 is recorded in `reports/data_readiness/readiness.json`.

        The raw Tier 1 source was independently rebuilt in a temporary directory. Both cleaned tables, the team crosswalk and the review queue were byte-identical to the committed outputs. The existing preprocessing tests and independent feature-state validator also passed. These checks establish reproducible structural cleaning; they do not establish that every retrospective annotation is correct.

        ### 2.2 Development period and evidence limits

        We use records from the selected cohort before **1 July 2026**. The latest observed development maps are in June. July–November outcomes are kept out of this analysis because exploratory findings can influence later modeling decisions. Dates follow the existing UTC parsing convention; the source timezone itself has not been independently confirmed.

        Player counts and rates retain metric-specific missingness. A zero-death map has undefined KD/KDA rather than an artificially large ratio. Participation rounds are inferred from full-map rounds, and damage/KAST numerators reconstructed from rounded rates are approximations. These assumptions particularly affect player profiles.
    '''), code('''
        from src.research_data import readiness_report
        readiness = readiness_report(analysis["data"])
        coverage = readiness["coverage"]
        show(pd.DataFrame([{"measure": k, "value": v} for k, v in coverage.items() if not isinstance(v, dict)]))
    ''', True), markdown(r'''
        ### 2.3 How much does the selection remove?

        Comparing all historical Tier 1 maps with a target sample beginning in 2025 confounds selection with calendar coverage. We instead compare source and selected maps over the same observed development period, and then restrict the comparison to the selected events. This is a descriptive audit of the selection, not an estimate of an unbiased population sampling probability.
    '''), code('''
        show(tables["selection_audit"])
        figure(figures["selection"])
        a = results["selection"]
        display(Markdown(f"""
        The selection retains **{a['selected_maps']:,}/{a['same_period_source_maps']:,} = {a['same_period_retention']:.1%}** of available source maps over the same period. Within selected events, it retains **{a['selected_maps']:,}/{a['selected_event_source_maps']:,} = {a['within_selected_events_retention']:.2%}**. This suggests that event selection explains most of the map reduction in this period. It does not remove the retrospective appearance-selection problem or justify generalizing to all professional CS2. Source completeness and team histories can still differ between included and excluded competition.
        """))
    ''', True), markdown(r'''
        ## 3. Statistical approach

        We report counts, means, distributions and uncertainty before significance tests. For map-level summaries, we resample whole series 2,000 times and retain all maps in each sampled series. Event-bootstrap sensitivities are saved separately. BO3 proportions use event clusters. A group containing a single event does not receive a misleading zero-width event-bootstrap interval.

        For the observed role-group means, the main intervals and contrasts use two-way player/event cluster covariance. Series-bootstrap intervals are retained as a sensitivity, rather than being mistaken for independent-player uncertainty. Holm correction is applied within each declared family of exploratory tests. These families do not constitute a project-wide confirmatory registration.

        Map tests combine only the five maps with common support across all recorded pools. They control for event and use event-cluster covariance. A broad seven-map picture and this narrower common-support test answer different questions. Per-pool event counts are small, so we do not present a large-sample per-pool Wald result as decisive evidence.

        All intervals are conditional on the available records and annotations. Resampling does not repair retrospective selection, missing vetoes or incorrect labels. A non-significant result does not establish equality.
    '''), markdown(r'''
        ## 4. E1: Do BO3s end in sweeps or reach a third map?

        For a series with a usable recorded BO3 format and final score, let

        $$F_g=\mathbf{1}(B_{g1}+B_{g2}=3),\qquad
        \widehat\pi_{\mathrm{full}}=\frac{\sum_gF_g}{N_3},\qquad
        \widehat\pi_{\mathrm{sweep}}=1-\widehat\pi_{\mathrm{full}}.$$

        Eligible final scores are 2–0, 0–2, 2–1 and 1–2. We use final series scores, including summaries whose selected map coverage is incomplete. Unknown/conflicting formats and incomplete final scores are excluded. Completion/default status is not independently verified for every series, so the estimand is the recorded-score cohort.
    '''), code('''
        figure(figures["E1_bo3"])
        show(tables["bo3_by_year"])
        b = results["bo3"]
        display(Markdown(f"""
        **Finding.** Of **{b['eligible']:,}** eligible BO3s, **{b['sweeps']:,} ({1-b['full_share']:.1%})** are sweeps and **{b['full']:,} ({b['full_share']:.1%})** reach a third map. The event-bootstrap interval for the three-map share is **{b['ci_low']:.1%}–{b['ci_high']:.1%}**. We retain **{b['incomplete_selected_map_series_retained']}** eligible series with incomplete selected-map coverage. Excluding all such series would change the study population for a reason unrelated to the recorded final score. The 2026 stratum covers January–June and should not be read as a full-season trend.
        """))
    ''', True), markdown(r'''
        Under a stylized model with independent maps and one constant team win probability $p$, the probability of a third map is $2p(1-p)$. It equals 0.5 only when $p=0.5$. Different map-specific strengths and veto choices invalidate a general claim that sweeps and three-map series should each occur half the time. We use that calculation as a reference, not a null model for all professional BO3s.

        ## 5. E2: Do maps differ in final round-score margin?

        For map $i$,

        $$W_i=\max(S_{i1},S_{i2}),\quad L_i=\min(S_{i1},S_{i2}),\quad
        G_i=W_i-L_i,\quad R_i=W_i+L_i.$$

        Within a recorded pool $e$, the map mean is $\overline G_{m,e}=n_{m,e}^{-1}\sum_{i:m_i=m,e_i=e}G_i$. We preserve rounds as the unit and examine distributions as well as means. The main paired figure uses the largest recorded seven-map set, selected by sample size. A recorded set is not proof of one unchanged official pool or patch.
    '''), code('''
        figure(figures["E2_E3_maps"])
        scope = tables["pool_scope"].loc[tables["pool_scope"].map_pool_id.eq(results["largest_recorded_pool"])]
        show(scope)
        figure(figures["E2_ecdf"])
        low, high = results["map_margin_min"], results["map_margin_max"]
        display(Markdown(f"""
        **Finding.** In this recorded pool, the observed means range from **{low['mean']:.2f} rounds on {low['map']}** to **{high['mean']:.2f} on {high['map']}**. The ECDF shows how much of the distribution lies at each margin, rather than reducing closeness to one number. We also export regulation-only means because overtime final margins are constrained to two, three or four rounds under the assumed rules.
        """))
    ''', True), markdown(r'''
        For a combined event-adjusted sensitivity, we restrict to Ancient, Dust2, Inferno, Mirage and Nuke, which have common support across all recorded pools, and fit

        $$G_i=\alpha_{\mathrm{event}(i)}+\sum_{m\ne\mathrm{Ancient}}\beta_m\mathbf{1}(m_i=m)+\varepsilon_i.$$

        The global hypothesis is $H_0:\beta_m=0$ for all four contrasts. It concerns these five maps under this additive model; it does not test every seven-map comparison or rule out pool-specific differences.
    '''), code('''
        a = tables["map_tests"].loc[lambda x: x.family.eq("map_margin")]
        show(a, ["test", "estimate", "ci_low", "ci_high", "p_raw", "p_holm", "n", "events"])
        g = a.loc[a.test.eq("global")].iloc[0]
        display(Markdown(f"The common-support global test has raw p = **{g.p_raw:.3f}** across **{int(g.events)} events**. This analysis does not provide strong evidence of different additive map means among those five maps. It also does not prove that map margins are identical. Opponent mix, veto and unverified patches remain possible explanations for observed patterns."))
    ''', True), markdown(r'''
        ## 6. E3: Overtime frequency and length

        For completed MR12 regulation with three-round overtime halves, a regulation winner has 13 rounds and the loser at most 11. An overtime score satisfies $W_i=13+3b$ and $W_i-L_i\in\{2,3,4\}$ for integer $b\ge1$. Records failing these patterns require review rather than automatic classification.

        $$\widehat p^{OT}_{m,e}=\frac{\sum_{i\in\mathcal M_{m,e}}OT_i}{|\mathcal M_{m,e}|},\qquad
        B_i^{OT}=\frac{W_i-13}{3},\qquad R_i^{OT}=R_i-24\quad(OT_i=1).$$

        Overtime rate uses all classifiable maps as its denominator. Overtime length uses only maps that reached overtime. We report regulation map rounds separately. The right-hand panel in Section 5 shows the main pool's overtime rates; the following figure describes length across the development sample.
    '''), code('''
        figure(figures["E3_length"])
        o = results["ot"]
        display(Markdown(f"""
        **Finding.** **{o['maps']:,}/{results['maps']:,} maps ({o['share']:.1%})** reached overtime. Conditional on overtime, **{o['first_block_share']:.1%}** finished in the first block. Additional overtime rounds average **{o['mean_extra_rounds']:.2f}**, with median **{o['median_extra_rounds']:.0f}** and P90 **{o['p90_extra_rounds']:.0f}**. The longest observed case has **{o['max_blocks']} blocks**; its source keys are retained in `long_overtime_trace.csv`.

        In the main pool, rates range from **{results['ot_rate_min']['rate']:.1%} on {results['ot_rate_min']['map']}** to **{results['ot_rate_max']['rate']:.1%} on {results['ot_rate_max']['map']}**. The common-support event-adjusted logistic test below asks about the same five-map subset used for the margin sensitivity. Its coefficients are log odds ratios, not changes in probability.
        """))
        a = tables["map_tests"].loc[lambda x: x.family.eq("map_overtime")].copy()
        a["odds_ratio"] = np.exp(a.estimate)
        show(a, ["test", "odds_ratio", "p_raw", "p_holm", "n", "events"])
    ''', True), markdown(r'''
        **What we cannot measure yet.** Final scores and series starts do not recover elapsed map minutes or minutes spent in overtime. Those require map/phase start and end times, with a stated treatment of pauses. We do not multiply rounds by a fixed number of seconds and present the result as observed duration.

        ## 7. E4: Which maps occur most often?

        For map $m$ in recorded pool $e$, occurrence share is

        $$f_{m,e}=\frac{N_{m,e}}{\sum_{m'\in\mathcal A_e}N_{m',e}}.$$

        We additionally split by calendar half-year when it crosses pools. In the heatmap, a dash means the map is outside that recorded set. A zero within a set would mean an available map had no observed occurrence. These are different states.

        For a complete-series exposure sensitivity, the denominator is the number of complete selected series whose recorded pool includes the map. The numerator counts played maps only within those same series. This gives played-map occurrence per eligible series, not active-pick probability. Organizer-verified pool evidence is flagged separately in the exported table.
    '''), code('''
        figure(figures["E4_occurrence"])
        winners = tables["map_occurrence"].loc[lambda x: x.most_observed]
        show(winners, ["calendar_half", "map_pool_id", "map_name_clean", "maps", "share"])
        show(tables["complete_series_map_exposure"], rows=10)
    ''', True), markdown(r'''
        **Finding and limit.** The table reports every tied most-observed map within its half-year/pool group. Pool A/B/C in the figure follow the chronological order of the pool-scope table in the appendix. Different exposure periods make one pooled multi-year count a poor popularity comparison. Veto steps, acting teams and available choices at each step are absent, so the current data cannot identify the most actively picked map.

        ## 8. E5: Do observed role groups have different performance?

        The planned duty groups are Entry, Rifler, IGL, Support and Lurker. The source annotations mix weapon and duty information. We therefore preserve their raw values and derive a separate codebook: a generic `Rifleman` becomes Rifler, a specific rifle duty takes precedence, and AWPer is kept as a weapon label while its five-duty primary role remains unknown. An IGL weapon is not inferred. All labels remain retrospective team-period estimates, rather than verified duties on each map.

        $$KD=K/D,\quad KDA=(K+A)/D,\quad KPR=K/R,\quad APR=A/R.$$

        KAST is a fraction and ADR remains damage per round. Map ratios with $D=0$ are undefined. The primary descriptive mean gives each valid player-map equal weight. The saved round/death-pooled ratios and player-balanced means answer different questions and are not silently substituted for it.
    '''), code('''
        figure(figures["E5_roles"])
        show(tables["role_coverage"])
        a = tables["role_means"].pivot(index="role_primary_plan", columns="metric", values="mean").reset_index()
        show(a, ["role_primary_plan", "metric_kda", "metric_adr", "metric_kast", "metric_apr"])
        show(tables["role_tests"], ["metric", "test", "estimate", "ci_low", "ci_high", "p_holm", "status"])
    ''', True), markdown(r'''
        **Interpretation.** The observed Entry group has the highest mean ADR and the IGL group the lowest. The IGL contrasts also show why we should keep the metrics separate: its ADR and KDA are lower, while its assist rate is higher relative to the equally weighted mean of the other four group means. The Support APR contrast does not support a simple assumption that a support label automatically implies more assists.

        The role tests use a saturated five-group mean model with two-way player/event covariance. The IGL and Support contrasts give equal weight to each of the other four role means; they are not a comparison against every other player-map pooled together. Four global metric tests, four IGL contrasts and the Support APR contrast form one Holm-adjusted exploratory family. These comparisons describe the available labels. Player selection, resources, opposition and the annotation process prevent interpreting a role coefficient as the effect of assigning that role.

        ## 9. E6: Recent player profiles and a radar benchmark

        We fix the 90-day window ending immediately before July 2026. A player needs at least 20 common-valid maps and 400 observed rounds for the main display. The six axes are pooled KPR, APR, KD, ADR, round-weighted KAST and $1-\sum D/\sum R$. Survival assumes full-map participation. For player $p$ and axis $k$,

        $$V_{pk}=\theta_{pk}/q_{.90,k},$$

        where $q_{.90,k}$ is the fixed eligible-player P90 for that window. Radius one is a reference ring, not a ceiling. All profiles share the same scale. The two actual examples are selected by highest and lowest pooled recent ADR; the dashed mean is a virtual player-balanced profile. They are not a ranking of overall skill.
    '''), code('''
        figure(figures["E6_profiles"])
        show(tables["radar_selected_profiles"], ["name", "maps", "series", "events", "rounds", "KPR", "APR", "KD", "ADR", "KAST", "Survival"])
        show(tables["radar_pointwise_intervals"])
        r = results["radar"]
        display(Markdown(f"**Coverage.** {r['eligible_players']} players meet the display gate, while {r['excluded_players']} other players observed in this fixed window do not. The radial intervals resample each selected player's whole series with shared draws across all six metrics. They are pointwise intervals conditional on a fixed reference and on selecting the displayed players; they do not remove the selection effect from choosing ADR extremes."))
        show(tables["observed_peak_90day_ADR"], ["name", "ADR", "maps", "window_start", "window_end_exclusive", "eligible_candidate_windows"], rows=8)
    ''', True), markdown(r'''
        The final table scans prespecified monthly endpoints for eligible 90-day ADR windows. It describes an observed peak within this archive, not a career-best or historical-best player. Different numbers of eligible windows create different opportunities to achieve a high maximum. We attach no ordinary post-selection confidence interval or stable-skill claim to these peaks.

        ## 10. E7: Does performance differ in later stages?

        We use only stage-date records marked `source_checked` for the main descriptive contrast. `Playoffs` is compared with `Group stage` and `Stage 1/2/3`, which are called pre-playoff stages here. We do not rename all groups Swiss. `Finals` can describe an entire event session and is not assumed to mean the championship final.

        The comparison pairs the **same player in the same event**, requiring at least two observed maps on each side. For each player-event pair, ADR is pooled by rounds within stage, and

        $$\Delta_{p,v}=ADR_{p,v,\mathrm{playoff}}-ADR_{p,v,\mathrm{preplayoff}}.$$

        Each eligible player-event pair receives equal weight in the overall descriptive contrast. This is a within-pair description, not the fully adjusted fixed-effect stage model proposed in the roadmap.
    '''), code('''
        figure(figures["E7_stages"])
        show(tables["stage_raw_means"])
        show(tables["stage_event_differences"])
        a = results["stage"]
        display(Markdown(f"""
        **Finding and limit.** The paired sample has **{a['paired_player_events']} player-event pairs**, **{a['paired_players']} players**, and only **{a['paired_events']} events**. The mean paired ADR change is **{a['mean_ADR_difference']:+.2f}**. Stage differences vary across events. Even a source-checked date field does not make the overall provisional review complete. With this support and no verified Swiss/QF/SF/final-round labels, we do not report a confirmatory adjusted stage test. Reaching playoffs also selects stronger players, teams and opponents. These data do not establish a psychological tendency under pressure.
        """))
    ''', True), markdown(r'''
        ## 11. E8: Is role diversity associated with KDA?

        We distinguish simultaneous weapon/duty tags from changes in primary duty across maps. For the latter, with five possible known duty labels,

        $$D_p=\sum_{r=1}^{5}\mathbf{1}(n_{pr}>0),\qquad
        H_p=-\frac{\sum_{r=1}^{5}\pi_{pr}\log\pi_{pr}}{\log5},\quad
        \pi_{pr}=n_{pr}/n_p.$$

        Unknown is not a sixth duty. We use each eligible player's latest 20 role-known, KDA-valid maps in the same fixed 90-day window, so players with more games do not mechanically accumulate more labels. KDA is pooled over those same 20 maps. Ties at a recorded series start are resolved deterministically by map key. The second panel uses small horizontal display jitter for the discrete label count only.
    '''), code('''
        figure(figures["E8_diversity"])
        d = results["diversity"]
        display(Markdown(f"""
        **Finding.** Of **{d.get('players', 0)}** eligible players, only **{d.get('players_with_multiple_labels', 0)}** has more than one observed duty label in this fixed-exposure window. The observed Spearman correlation is approximately **{d.get('rho', float('nan')):.3f}**, but that number is driven by almost no variation in the explanatory variable. It is not evidence that flexibility has no relationship with performance. Only **{d['valid_replicates']}/{results['replicates']}** modal-team bootstrap draws have usable variation, so an interval is withheld. The current scouting-period labels cannot answer the intended question about actual map-to-map flexibility. More observations with unchanged labels would not solve this measurement problem.
        """))
        show(tables["role_diversity_fixed20"].sort_values("role_entropy", ascending=False), rows=10)
    ''', True), markdown(r'''
        ## 12. E9: Which same-role opposing performances differ most?

        For role $r$ on a map, the primary comparison is the difference between the two teams' role-group means:

        $$\Delta_{ir}^{M}=\frac{1}{|\mathcal P_{i1r}|}\sum_{p\in\mathcal P_{i1r}}M_{ip}
        -\frac{1}{|\mathcal P_{i2r}|}\sum_{q\in\mathcal P_{i2r}}M_{iq}.$$

        A missing opposing role is unavailable, not zero. Separately, we enumerate same-map, same-role cross-team pairs and rank absolute gaps **within each metric**. This permits the requested player/match lookup without choosing a different opponent after seeing each player's result. Non-unique pairings are flagged. The source-side orientation is retained, and extreme rows are independently checked against the cleaned source's player IDs and raw counts.
    '''), code('''
        figure(figures["E9_matchups"])
        a = tables["role_matchup_extremes"].loc[lambda x: x.metric.eq("metric_adr")]
        show(a, ["canonical_player_name_1", "canonical_player_name_2", "role_primary_plan", "map_name_clean", "series_start", "metric_adr_1", "metric_adr_2", "signed_difference", "unique_one_to_one", "map_key"], rows=8)
    ''', True), markdown(r'''
        These are same-map statistical contrasts. They are not direct duel win rates, which require kill-by-opponent or round-level records. Selected single-map maxima do not establish a stable skill gap or a player consistently countering another player. The labels are still period estimates, so the same-role interpretation is provisional. The exported tables retain both the role-group differences and traceable extreme pairs for every metric.

        ## 13. Discussion and main findings

        The first questions have clear descriptive answers in this selected development sample. Sweeps are more common than three-map BO3s. About one in eight maps reaches overtime, and most overtime maps finish in their first block. Map margins and overtime vary descriptively, but the common-support tests do not establish broad additive differences among the five shared maps. They also do not prove equality among every map.

        The player results require more care. Observed role means differ, but roles are entangled with player ability, resources, opponents and how the labels were assigned. A radar chart can make a recent profile easier to compare; its area is not a validated ability score. Stage labels permit a limited within-player/event description, while sparse label changes leave the role-diversity question largely unanswered.

        The cleaning is sufficiently reproducible to generate these figures. Completing every original interpretation still needs additional evidence: per-map duty labels, validated stage formats and knockout rounds, official pool/patch details, vetoes, and real map/phase timestamps. Those are data requirements rather than reasons to silently invent measurements. Prediction is handled in the separate notebook using earlier information only.

        ## Appendix: pool sensitivity, output files and references
    '''), code('''
        figure(figures["map_pool_sensitivity"])
        show(tables["pool_scope"])
        display(Markdown(f"All aggregate tables, trace records, SVGs and PNGs were regenerated under `{analysis['out'].relative_to(ROOT)}`. Seed: {results['seed']}; bootstrap resamples: {results['replicates']}. Input checksums are in `reports/data_readiness/readiness.json`."))
    ''', True), markdown(r'''
        **Data and internal methods.** [Kaggle dataset](https://www.kaggle.com/datasets/ektarr/counter-strike-pro-matches); [competition cleaning](../src/preprocess/README.md); [selection alignment](../src/align_match/README.md); [event metadata and evidence limits](../Ellie/README.md); [data workflow](../docs/data_workflow.md).

        **Statistical references.** [statsmodels: two-way cluster covariance](https://www.statsmodels.org/stable/generated/statsmodels.stats.sandwich_covariance.cov_cluster_2groups.html); [Cameron and Miller: cluster-robust inference](https://cameron.econ.ucdavis.edu/research/Cameron_Miller_Cluster_Robust_October152013.pdf); [SciPy: Spearman correlation and constant inputs](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.spearmanr.html).

        No external study's numerical results are presented as findings from this dataset. Model validation and any future independent-test result belong to Part II.
    ''')]
    return cells


def model_notebook():
    return [markdown(r'''
        # Estimating single-map win probabilities from pre-series information
        ### Chronological model development in Tier 1 CS2

        Rain · Ellie · William · Bryan

        This notebook runs the common Part II comparison. It uses the complete eligible training prefixes, saves the results, and fits a final candidate on pre-July development data. It runs on CPU; the same environment works on the teammate's RTX 5070 Ti computer without requiring CUDA. Part I is in `01_eda_report.ipynb`.
    '''), code(SETUP, True), markdown(r'''
        ## Abstract

        We estimate a canonical team's probability of winning one played map using historical player performance, roster continuity, overall form, current-map experience and available workload proxies. Model development follows whole-series chronological splits. We compare logistic regression, ridge, lasso, PCA plus logistic regression, spline logistic regression, random forest and histogram gradient boosting. Hyperparameters are chosen within earlier inner prefixes, and published probabilities enforce team-swap symmetry. Outer-quarter results are used for development choices and therefore are not a final unbiased performance estimate. The notebook also reports training-size sensitivity, calibration diagnostics and the limits of requested horizons when the selected target cohort starts in 2025. July–November reserved-test outcomes remain unexamined.

        ## 1. Prediction target and information set

        Given a known played map and an assumed known five-player lineup for each team,

        $$Y_i=\mathbf1(S_{i1}>S_{i2}),\qquad p_i=P(Y_i=1\mid\mathcal I_i).$$

        $\mathcal I_i$ contains only pre-series information. We freeze all maps within the same series before that series starts. A historical result is eligible only when its recorded start plus a 24-hour availability proxy is strictly earlier than the current series start. This proxy is not a verified publication timestamp. Real-time lineup and map announcement availability are also not independently verified, so the study remains a retrospective conditional prediction exercise.

        Current-map kills, scores, overtime, final series length and retrospective roles are not predictors. They are legitimate outcomes in Part I, but would leak information here. Nationality is not substituted for verified communication language.

        ## 2. Features and data controls

        Core block A contains each team's KD, APR, KAST and ADR: eight player-performance columns, plus shared quality controls. For player $p$, using eligible historical maps and weight $\omega_j$,

        $$\widetilde{KD}_p=\frac{\sum_j\omega_jK_{jp}+r_0k_0}{\sum_j\omega_jD_{jp}+r_0d_0},\qquad
        \widetilde{APR}_p=\frac{\sum_j\omega_jA_{jp}+r_0a_0}{\sum_j\omega_jR_{jp}+r_0}.$$

        ADR and KAST use round-weighted numerators and the same pseudo-round denominator. Priors are as-of; $r_0=100$ pseudo-rounds in the reference release. Each team's value is the equal-weight mean of its current five players' estimates. It is not an average of raw map-level KD ratios or a pooled five-player KD.

        Block B adds 90-day roster continuity and 180-day smoothed team form. Block C adds current-map 90-day smoothed win rate and map count. Block D adds observed start-gap and seven-day map-load differences, with planned age/language columns remaining unavailable and inactive when entirely missing. All blocks retain the same quality controls and target maps.
    '''), code('''
        from src.research_data import load_research_data
        from src.features import FEATURE_BLOCKS
        data = load_research_data(ROOT)
        show(pd.DataFrame([{"block": name, "candidate_columns": len(columns), "columns": ", ".join(columns)} for name, columns in FEATURE_BLOCKS.items()]))
        display(Markdown(f"The development feature table has **{len(data.features):,} maps** before July 2026. The loader verifies its map keys and canonical labels against the latest aligned competition scores before fitting."))
    ''', True), markdown(r'''
        ## 3. Chronological validation and compute controls

        Outer fold A validates on 2026 Q1; fold B validates on Q2. Each outer training prefix has three earlier monthly inner validation periods for hyperparameter selection. Maps from the same series stay together. Training labels must be available before the declared fit cutoff. Medians, shared team scales, PCA loadings and spline knots are fitted only on the corresponding training prefix.

        The horizon screen compares 6, 12, 18 and 24 months, plus fixed 2024+ and 2025+ starts, with a reference ridge configuration. The block screen and method comparison follow the roadmap. Because outer quarters are used to select the horizon and block, their resulting scores are development comparisons. Inner tuning prevents direct estimator fitting on those validation maps; it does not undo selection optimism from reusing them for development.

        `standard` runs all seven model families with a bounded grid. `extended` expands the declared method grids to the roadmap's 91 configurations across the model families; it uses more CPU fits, not more independent observations. `smoke` is for checking installation. No preset randomly subsamples training maps.
    '''), code('''
        SEARCH_PROFILE = os.environ.get("CS2_SEARCH_PROFILE", "standard")
        WORKERS = min(4, os.cpu_count() or 1)
        RANDOM_SEED = 20261116
        RUN_PLAYER_WINDOW_STUDY = os.environ.get("CS2_WINDOW_STUDY", "0") == "1"
        # Optional full roadmap screen. The default reference is 90 days, uniform weights.
        FEATURE_VARIANT = None
        if RUN_PLAYER_WINDOW_STUDY:
            from src.model_training import run_player_window_study
            window_scores, window_comparison = run_player_window_study(ROOT, RANDOM_SEED, WORKERS)
            show(window_comparison)
            winning_window = window_comparison.iloc[0]["window"]
            FEATURE_VARIANT = ROOT / window_scores.loc[window_scores.window.eq(winning_window), "feature_path"].iloc[0]
        else:
            display(Markdown("The saved reference comparison uses **90-day uniform player history**. This is a reference choice, not an empirically established optimal player window. Set `RUN_PLAYER_WINDOW_STUDY=True` to rebuild and compare all seven planned player-window/decay configurations without overwriting the frozen release."))
    '''), markdown(r'''
        ## 4. Estimators, regularization and probabilities

        The linear baseline models a raw probability $q(x)=\sigma(\beta_0+\beta^\top x)$. Ridge and lasso minimize mean log loss plus respectively $\lambda\|\beta\|_2^2/2$ or $\lambda\|\beta\|_1$. For the pinned scikit-learn loss convention, the implementation converts each fold's chosen penalty by $C=1/(n_{train}\lambda)$. Unpenalized logistic uses $C=\infty$.

        PCA and spline transformations are fitted inside each training prefix. Spline terms are applied to the continuous core player metrics; other active predictors pass through linearly. Random forest and histogram GB use the same training-only imputation with unstandardized values. GB's automatic random early-stopping split is disabled.

        If $Sx$ swaps teams, the published probability is

        $$p(x)=\frac{q(x)+1-q(Sx)}2,\qquad p(Sx)=1-p(x).$$

        Swapping happens in the raw features before the same fitted transform. This notebook checks the equality numerically for every evaluated model. Coefficients of $q$ are not directly coefficients of the symmetrized probability $p$.

        The main comparison metric is log loss, with Brier score, AUC and threshold-0.5 accuracy as supplementary descriptions:

        $$LL=-\frac1n\sum_i[y_i\log p_i+(1-y_i)\log(1-p_i)],\qquad
        BS=\frac1n\sum_i(y_i-p_i)^2.$$

        Numerical clipping at $10^{-7}$ is recorded for log loss. It is not a data-driven threshold or probability calibration step.
    '''), code('''
        from src.model_training import run_training, candidate_grid, METHODS
        show(pd.DataFrame([{"method": name, "candidates": len(candidate_grid(name, SEARCH_PROFILE))} for name in METHODS]))
        model_run = run_training(ROOT, profile=SEARCH_PROFILE, seed=RANDOM_SEED, workers=WORKERS, feature_path=FEATURE_VARIANT)
        model_tables, model_results, model_figures = model_run["tables"], model_run["summary"], model_run["figures"]
    '''), markdown(r'''
        ## 5. Training horizon and feature-block results

        Requested horizons must be interpreted through actual source coverage. Selecting an 18- or 24-month label does not create training cases from years absent from the selected target cohort. The horizon table records the first training case, whether the full requested span exists and a digest of training map keys. Identical digests mean identical actual training samples.
    '''), code('''
        show(model_tables["horizon_scores"], ["fold", "horizon", "training_maps", "first_training_case", "full_requested_horizon_available", "log_loss"])
        show(model_tables["pooled_block_scores"], ["block", "pooled_log_loss"])
        m = model_results
        display(Markdown(f"""
        The selected reference label is **{m['selected_horizon']}**, with block **{m['selected_block']}**. Horizons with identical training keys in both folds are **{', '.join(m['horizons_with_identical_training_keys'])}**. Full requested coverage in both folds: **{m['full_requested_horizon_available_in_both_folds']}**. Where keys coincide, the result cannot distinguish a real 18-month archive from a 24-month archive. Older source history contributes to as-of player features, but the selected target cohort still begins in 2025.
        """))
    ''', True), markdown(r'''
        ## 6. Development comparison and uncertainty

        Each method is evaluated on the same validation map keys. The summary pools the two quarters by map count. Series-bootstrap intervals and paired loss differences are conditional on the fitted predictions and the development selection; they do not cover the full uncertainty from selecting windows, blocks and methods.
    '''), code('''
        figure(model_figures["comparison"])
        show(model_tables["pooled_model_scores"], ["method", "log_loss", "ci_low", "ci_high", "brier", "auc", "accuracy", "maps"])
        show(model_tables["fold_model_scores"], ["method", "fold", "training_maps", "log_loss", "brier", "symmetry_error"])
        show(model_tables["loss_difference_vs_ridge"], ["method", "mean", "ci_low", "ci_high"])
        m = model_results
        display(Markdown(f"""
        **Observed development result.** The lowest pooled score among the seven model families is **{m['best_development_method']}**, with log loss **{m['best_development_log_loss']:.4f}** across **{m['development_validation_maps']:,} maps / {m['development_validation_series']:,} series**. This is a provisional development ranking. The paired differences show whether a small apparent lead is distinguishable from ridge under the stated resampling scheme. A more complicated method does not receive stronger support merely because its point estimate is the smallest.
        """))
        if m["best_development_method"] != "ridge":
            contrast = model_tables["loss_difference_vs_ridge"].loc[lambda x: x.method.eq(m["best_development_method"])].iloc[0]
            interpretation = "The interval includes zero, so this comparison does not establish a clear improvement over ridge." if contrast.ci_low <= 0 <= contrast.ci_high else "The conditional interval excludes zero; selection optimism and the independent-test requirement still apply."
            display(Markdown(f"Its mean log-loss difference from ridge is **{contrast['mean']:+.4f}**, with conditional 95% interval **[{contrast.ci_low:+.4f}, {contrast.ci_high:+.4f}]**. {interpretation}"))
    ''', True), markdown(r'''
        ## 7. Reliability and data-scale sensitivity

        The reliability plot bins development probabilities and compares their mean with observed map win fractions. A diagonal reference helps identify systematic overconfidence or underconfidence. It is a diagnostic, not proof of calibration on future matches. No additional calibration or threshold is fitted to these validation outcomes.

        The learning curve fixes the validation cohort and includes increasing fractions of the most recent earlier training **series**. We retain whole series and refit preprocessing each time. This provides a practical view of whether extra earlier cases help under the reference feature configuration. It is different from changing the per-player history window.
    '''), code('''
        figure(model_figures["reliability"])
        figure(model_figures["scale"])
        show(model_tables["learning_curves"], ["fold", "fraction", "training_maps", "training_series", "log_loss"])
    ''', True), markdown(r'''
        ## 8. A fitted full-development candidate and the next handoff

        After the development comparison, the chosen method's parameters are tuned using the final prefix's April/May/June inner periods. A candidate is then fitted on all eligible training cases before 1 July. This supplies a usable fitted model without opening the reserved test. Its preprocessing state, parameters and training-key digest are exported alongside the development results.
    '''), code('''
        m = model_results
        show(pd.DataFrame([{"method": m["best_development_method"], "training_maps": m["final_candidate_training_maps"],
              "parameters": str(m["final_candidate_parameters"]), "reserved_test_examined": m["reserved_test_outcomes_examined"]}]))
        display(Markdown(f"The local fitted candidate is saved at `{(model_run['out'] / 'models/final_candidate.joblib').relative_to(ROOT)}`. Model binaries are generated locally and are excluded from Git; configurations, predictions, score tables and figures are committed for review. Re-running this notebook rebuilds the binary in the installed environment."))
    ''', True), markdown(r'''
        Before final testing, the team should review the declared feature window, cohort limitations and candidate configuration. The saved `candidate_configuration_to_review.json` deliberately records `configuration_frozen=false`. Final testing is a later locked step; the notebook does not automatically inspect reserved labels or continue searching until a test result improves.

        ## 9. Discussion and limitations

        This sample supports complete development runs of all seven planned model families on ordinary local hardware. More GPU capacity does not create new match information. The extended grid can examine the declared candidates more thoroughly, while adding increasingly flexible estimators also increases selection opportunities and overfitting risk.

        The current result remains conditional on the retrospective wanted cohort, assumed availability of lineups/maps and a start-time-based publication proxy. KD depends on opposition and schedule; the existing opponent-context tables are not a fitted recursive opponent-adjusted KD. That extension requires its own training-only estimation and validation. Missing verified age and communication fields are not filled from country proxies.

        The independent test remains necessary. The development quarters have been used for horizon, block and method choices, so their best score cannot be advertised as an unbiased final estimate. The optional player-window study is required before claiming that 90 days, rather than 30/60/180 days or a decay alternative, is optimal.

        ## References and reproducibility

        [scikit-learn: logistic regression and penalty conventions](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html); [linear-model objective definitions](https://scikit-learn.org/stable/modules/linear_model.html); [data workflow and feature release](../docs/data_workflow.md); [opponent-adjusted KD proposal](../docs/Opponent_adjusted_KD.md).

        Exact candidate grids, inner-fold selections, preprocessing states, training-key digests, validation predictions and software versions are exported under `reports/part2_model/`. The notebook uses the same source checks as Part I. Windows users can run it in the documented Python 3.12 environment with an ordinary CPU kernel; increasing `WORKERS` affects forest parallelism, not the target population.
    ''')]


def build():
    out = ROOT / "notebooks"
    for filename, cells in [("01_eda_report.ipynb", eda_notebook()), ("02_model_training.ipynb", model_notebook())]:
        book = nbf.v4.new_notebook(cells=cells)
        book.metadata = {"kernelspec": {"display_name": "CS2 Analysis (Python 3.12)", "language": "python", "name": "cs2-analysis"},
              "language_info": {"name": "python", "version": "3.12"},
              "authors": [{"name": "Rain, Ellie, William, Bryan"}]}
        for i, cell in enumerate(book.cells): cell.id = f"{filename[:2]}-{i:03d}"
        nbf.validate(book)
        nbf.write(book, out / filename)
        print(out / filename)


if __name__ == "__main__":
    build()
