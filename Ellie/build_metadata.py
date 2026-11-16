"""Build Ellie’s two CSV lookup tables from the aligned competition data.

Stage boundaries combine event-page evidence and date-gap inference. A date-only
rule is used only where the stages do not overlap on that date.
"""

import csv
import re
import unicodedata
from collections import Counter, defaultdict
from datetime import date
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SERIES = ROOT / "src/align_match/output/tier1_series_aligned.csv"
GAMES = ROOT / "src/align_match/output/tier1_games_aligned.csv"
OUT = Path(__file__).resolve().parent

# tournament | reference | location of LAN portion | stage name:start:end[, ...]
# Date ranges describe the selected series, not every game in the full tournament.
EVENTS = """BLAST Bounty Fall 2025|https://blast.tv/cs/tournaments/bounty-2025-season-2/match?view=results|Malta|Finals:2025-08-14:2025-08-17
BLAST Bounty Spring 2025|https://blast.tv/cs/tournaments/bounty-2025-season-1|Copenhagen, Denmark|Finals:2025-01-23:2025-01-26
BLAST Bounty Summer 2026|https://blast.tv/cs/tournaments/bounty-2026-season-2/match?view=results|Malta|Finals:2026-07-30:2026-08-02
BLAST Bounty Winter 2026|https://blast.tv/cs/tournaments/bounty-2026-season-1/match|Malta|Finals:2026-01-22:2026-01-25
BLAST Open Fall 2026|https://blast.tv/cs/tournaments/open-2026-season-2/match?view=results|Copenhagen, Denmark / Porto, Portugal|Group stage:2026-08-26:2026-08-31,Playoffs:2026-09-04:2026-09-06
BLAST Open Lisbon 2025|https://blast.tv/cs/tournaments/open-2025-season-1/match?view=results|Copenhagen, Denmark / Lisbon, Portugal|Group stage:2025-03-19:2025-03-24,Playoffs:2025-03-28:2025-03-30
BLAST Open London 2025|https://blast.tv/cs/tournaments/open-2025-season-2/match?view=results|London, UK|Playoffs:2025-09-05:2025-09-07
BLAST Open Spring 2026|https://blast.tv/cs/tournaments/open-2026-season-1/match?view=results|Copenhagen, Denmark / Rotterdam, Netherlands|Group stage:2026-03-18:2026-03-23,Playoffs:2026-03-27:2026-03-29
BLAST Rivals Fall 2025|https://blast.tv/cs/tournaments/rivals-2025-season-2/match|Hong Kong, China|Group stage:2025-11-12:2025-11-13,Playoffs:2025-11-14:2025-11-16
BLAST Rivals Spring 2025|https://blast.tv/cs/tournaments/rivals-2025-season-1/match?view=results|Copenhagen, Denmark|Group stage:2025-04-30:2025-05-01,Playoffs:2025-05-02:2025-05-04
BLAST Rivals Spring 2026|https://blast.tv/cs/tournaments/rivals-2026-season-1/match?view=results|Fort Worth, USA|Group stage:2026-04-29:2026-04-30,Playoffs:2026-05-01:2026-05-03
BLAST.tv Austin Major 2025|https://www.hltv.org/events/7902/blasttv-austin-major-2025|Austin, USA|Stage 1:2025-06-03:2025-06-06,Stage 2:2025-06-07:2025-06-10,Stage 3:2025-06-12:2025-06-16,Playoffs:2025-06-19:2025-06-22
CS Asia Championships 2026|https://www.hltv.org/events/8263/cs-asia-championships-2026|Shanghai, China|Group stage:2026-05-20:2026-05-22,Playoffs:2026-05-23:2026-05-24
CS2 Asia Championships 2025|https://www.hltv.org/events/8027/cs-asia-championships-2025|Shanghai, China|Group stage:2025-10-14:2025-10-16,Playoffs:2025-10-17:2025-10-19
ESL Pro League Season 21|https://www.hltv.org/news/41085/esl-pro-league-season-21-teams-format-schedule-prizes-fantasy-talent|Stockholm, Sweden|Stage 1:2025-03-01:2025-03-05,Stage 2:2025-03-07:2025-03-11,Playoffs:2025-03-13:2025-03-16
ESL Pro League Season 22|https://www.hltv.org/events/8040/esl-pro-league-season-22|Stockholm, Sweden|Stage 1:2025-09-28:2025-10-02,Stage 2:2025-10-04:2025-10-08,Playoffs:2025-10-10:2025-10-12
ESL Pro League Season 23|https://pro.eslgaming.com/tour/2025/11/esl-pro-league-season-24-additional-information/|Stockholm, Sweden|Stage 1:2026-03-01:2026-03-05,Stage 2:2026-03-06:2026-03-10,Playoffs:2026-03-13:2026-03-15
ESL Pro League Season 24|https://pro.eslgaming.com/tour/details/esl-pro-league-season-24/|Katowice, Poland|Group stage:2026-10-03:2026-10-07,Playoffs:2026-10-09:2026-10-11
Esports World Cup 2025 по CS2|https://www.hltv.org/events/8039/esports-world-cup-2025|Riyadh, Saudi Arabia|Playoffs:2025-08-20:2025-08-24
Esports World Cup 2026 по CS2|https://www.hltv.org/events/8261/esports-world-cup-2026|Paris, France|Group stage:2026-08-12:2026-08-16,Playoffs:2026-08-19:2026-08-23
FISSURE PLAYGROUND 1 — CS|https://www.hltv.org/news/42168/fissure-playground-1-teams-format-schedule-prizes-talent-fantasy|Belgrade, Serbia|Group stage:2025-07-15:2025-07-17,Playoffs:2025-07-18:2025-07-20
FISSURE PLAYGROUND 2 — CS|https://fissure.pro/news/fissure-playground-2-cs-first-6-teams-announced|Belgrade, Serbia|Group stage:2025-09-12:2025-09-17,Playoffs:2025-09-19:2025-09-21
FISSURE Playground #3|https://www.hltv.org/news/45462/fissure-playground-3-teams-format-schedule-prizes-fantasy|Suzhou, China|Group stage:2026-09-08:2026-09-10,Playoffs:2026-09-11:2026-09-13
IEM Atlanta 2026|https://www.hltv.org/events/8243/iem-atlanta-2026|Atlanta, USA|Group stage:2026-05-11:2026-05-14,Playoffs:2026-05-16:2026-05-17
IEM Beijing 2026|https://www.hltv.org/events/8245/iem-beijing-2026|Beijing, China|Group stage:2026-11-02:2026-11-04,Playoffs:2026-11-06:2026-11-07
IEM Chengdu 2025|https://www.hltv.org/events/8041/iem-chengdu-2025|Chengdu, China|Group stage:2025-11-03:2025-11-05,Playoffs:2025-11-07:2025-11-09
IEM Cologne 2025|https://www.hltv.org/events/8038/iem-cologne-2025|Cologne, Germany|Stage 1:2025-07-23:2025-07-25,Group stage:2025-07-26:2025-07-29,Playoffs:2025-08-01:2025-08-03
IEM Cologne Major 2026|https://www.hltv.org/events/8301/iem-cologne-major-2026|Cologne, Germany|Stage 1:2026-06-02:2026-06-05,Stage 2:2026-06-06:2026-06-09,Stage 3:2026-06-11:2026-06-15,Playoffs:2026-06-18:2026-06-21
IEM Dallas 2025|https://www.hltv.org/events/8037/iem-dallas-2025|Dallas, USA|Group stage:2025-05-19:2025-05-22,Playoffs:2025-05-23:2025-05-25
IEM Katowice 2025|https://www.hltv.org/events/8034/iem-katowice-2025|Katowice, Poland|Stage 1:2025-01-29:2025-01-31,Group stage:2025-02-01:2025-02-04,Playoffs:2025-02-07:2025-02-09
IEM Krakow 2026|https://www.hltv.org/events/8240/iem-krakw-2026|Krakow, Poland|Stage 1:2026-01-28:2026-01-30,Group stage:2026-01-31:2026-02-03,Playoffs:2026-02-06:2026-02-08
IEM Melbourne 2025|https://www.hltv.org/events/8036/iem-melbourne-2025|Melbourne, Australia|Group stage:2025-04-21:2025-04-23,Playoffs:2025-04-25:2025-04-27
IEM Rio 2026|https://www.hltv.org/events/8242/iem-rio-2026|Rio de Janeiro, Brazil|Group stage:2026-04-13:2026-04-16,Playoffs:2026-04-17:2026-04-19
PGL Astana 2025|https://www.hltv.org/events/8045/pgl-astana-2025|Astana, Kazakhstan|Group stage:2025-05-10:2025-05-14,Playoffs:2025-05-16:2025-05-18
PGL Astana 2026|https://www.hltv.org/events/8049/pgl-astana-2026|Astana, Kazakhstan|Group stage:2026-05-09:2026-05-13,Playoffs:2026-05-15:2026-05-17
PGL Bucharest 2025|https://www.hltv.org/events/8044/pgl-bucharest-2025|Bucharest, Romania|Group stage:2025-04-06:2025-04-10,Playoffs:2025-04-11:2025-04-13
PGL Bucharest 2026|https://www.hltv.org/events/8048/pgl-bucharest-2026|Bucharest, Romania|Group stage:2026-04-04:2026-04-08,Playoffs:2026-04-09:2026-04-11
PGL Cluj-Napoca 2025|https://www.hltv.org/events/8043/pgl-cluj-napoca-2025|Cluj-Napoca, Romania|Group stage:2025-02-14:2025-02-18,Playoffs:2025-02-21:2025-02-23
PGL Cluj-Napoca 2026|https://www.hltv.org/events/8047/pgl-cluj-napoca-2026|Cluj-Napoca, Romania|Group stage:2026-02-14:2026-02-18,Playoffs:2026-02-20:2026-02-22
PGL Masters Bucharest 2025|https://www.hltv.org/events/8046/pgl-masters-bucharest-2025|Bucharest, Romania|Group stage:2025-10-26:2025-10-30,Playoffs:2025-10-31:2025-11-01
PGL Masters Bucharest 2026|https://www.hltv.org/events/8050/pgl-masters-bucharest-2026|Bucharest, Romania|Group stage:2026-10-24:2026-10-28,Playoffs:2026-10-29:2026-10-31
StarLadder Budapest Major 2025|https://www.hltv.org/events/8042/starladder-budapest-major-2025|Budapest, Hungary|Stage 1:2025-11-24:2025-11-27,Stage 2:2025-11-29:2025-12-02,Stage 3:2025-12-04:2025-12-07,Playoffs:2025-12-11:2025-12-14
StarLadder StarSeries Fall 2025|https://www.hltv.org/events/8539/starladder-starseries-fall-2025|Budapest, Hungary|Double-elimination bracket:2025-09-18:2025-09-21
StarLadder StarSeries Fall 2026|https://www.starladder.com/en/news/starladder-announces-starseries-20-for-2026-anniversary-season-overview-format-and-prize-pool|Barcelona, Spain|Double-elimination bracket:2026-09-17:2026-09-20
Thunderpick World Championship 2025|https://www.hltv.org/events/8067/thunderpick-world-championship-2025;https://www.strafe.com/news/read/thunderpick-world-championship-2025-teams-format-schedule-results-and-more/|Malta|Group stage:2025-10-15:2025-10-17,Playoffs:2025-10-18:2025-10-19
Thunderpick World Championship 2026|https://www.hltv.org/events/8932/thunderpick-world-championship-2026;https://www.pickr.gg/blog/thunderpick-world-championship-2026-cs2-preview|Malta|Group stage:2026-10-14:2026-10-16,Playoffs:2026-10-17:2026-10-18
XSE Pro League 2026|https://liquipedia.net/counterstrike/XSE_Pro_League/2026|Guangzhou, China|Group stage:2026-07-01:2026-07-05,Playoffs:2026-07-09:2026-07-12"""


def slug(value):
    value = unicodedata.normalize("NFKD", value)
    value = value.encode("ascii", "ignore").decode().lower()
    return re.sub(r"_+", "_", re.sub(r"[^a-z0-9]+", "_", value)).strip("_")


def read_rows(path):
    with path.open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def main():
    series, games = read_rows(SERIES), read_rows(GAMES)
    assert len(series) == 1652 and len(games) == 3569
    names = {row["tournament"] for row in series}
    observed = defaultdict(set)
    for row in games:
        if row["map_name"]:
            observed[row["tournament"]].add(row["map_name"])
    assert len(names) == 47

    stages, mapping = [], []
    rule_by_event = {}
    for line in EVENTS.splitlines():
        tournament, source, location, rules_text = line.split("|", 3)
        assert tournament not in rule_by_event
        rules = []
        for rule in rules_text.split(","):
            stage_name, start, end = rule.split(":")
            assert date.fromisoformat(start) <= date.fromisoformat(end)
            rules.append((stage_name, start, end))
        rule_by_event[tournament] = (source, location, rules)
    assert names == set(rule_by_event), (names - set(rule_by_event), set(rule_by_event) - names)

    # For the three small selected subsets, only five or six maps were played.
    # These complete seven-map sets need independent source confirmation.
    pool_completion = {
        "BLAST Bounty Spring 2025": {"Ancient", "Anubis", "Dust2", "Inferno", "Mirage", "Nuke", "Train"},
        "BLAST Open London 2025": {"Ancient", "Dust2", "Inferno", "Mirage", "Nuke", "Overpass", "Train"},
        "StarLadder StarSeries Fall 2025": {"Ancient", "Dust2", "Inferno", "Mirage", "Nuke", "Overpass", "Train"},
    }
    source_checked_stages = {
        "BLAST Bounty Fall 2025", "BLAST Bounty Spring 2025", "BLAST Bounty Summer 2026",
        "BLAST Bounty Winter 2026", "BLAST Open Fall 2026", "BLAST Open Lisbon 2025",
        "BLAST Open London 2025", "BLAST Open Spring 2026", "BLAST Rivals Fall 2025",
        "BLAST Rivals Spring 2025", "BLAST Rivals Spring 2026", "ESL Pro League Season 24",
        "Esports World Cup 2025 по CS2", "Esports World Cup 2026 по CS2",
        "FISSURE PLAYGROUND 1 — CS", "FISSURE PLAYGROUND 2 — CS", "FISSURE Playground #3",
        "StarLadder StarSeries Fall 2025", "StarLadder StarSeries Fall 2026",
        "Thunderpick World Championship 2025", "Thunderpick World Championship 2026",
        "XSE Pro League 2026",
    }
    for tournament in sorted(names):
        source, location, rules = rule_by_event[tournament]
        maps = pool_completion.get(tournament, observed[tournament])
        assert len(maps) == 7 and observed[tournament] <= maps
        pool_status = "organizer_verified" if tournament.startswith("BLAST ") else "seven_maps_observed_in_aligned_games"
        if tournament in pool_completion:
            pool_status = "source_completed_from_selected_subset"
        map_pool = ";".join(sorted(maps))
        pool_id = "pool_" + slug("_".join(sorted(maps)))
        for stage_name, start, end in rules:
            sid = slug(tournament) + "_" + slug(stage_name)
            venue_type = "LAN"
            city = location
            venue = "unknown"
            notes = "Stage dates apply to selected aligned series; patch version requires independent per-match research."
            if tournament == "ESL Pro League Season 23" and stage_name != "Playoffs":
                venue_type, city = "Online", "Online"
            if tournament == "FISSURE PLAYGROUND 1 — CS" and stage_name == "Group stage":
                venue_type = "unknown"
                notes += " Sources conflict on whether group matches were online or closed-studio LAN."
            if tournament == "FISSURE PLAYGROUND 2 — CS" and stage_name == "Group stage":
                venue_type = "unknown"
                notes += " Organizer confirms dates but not whether group matches were online or closed-studio LAN."
            if tournament == "BLAST Open London 2025":
                venue = "OVO Arena Wembley"
            if tournament == "BLAST Open Lisbon 2025":
                city = "Copenhagen, Denmark" if stage_name == "Group stage" else "Lisbon, Portugal"
                venue = "BLAST Studios Copenhagen" if stage_name == "Group stage" else "MEO Arena"
            if tournament == "BLAST Bounty Spring 2025":
                venue = "BLAST Studios Copenhagen"
            if tournament == "BLAST Open Fall 2026":
                city = "Copenhagen, Denmark" if stage_name == "Group stage" else "Porto, Portugal"
                venue = "BLAST Studios Copenhagen" if stage_name == "Group stage" else "Super Bock Arena"
            if tournament == "BLAST Open Spring 2026":
                city = "Copenhagen, Denmark" if stage_name == "Group stage" else "Rotterdam, Netherlands"
                venue = "BLAST Studios Copenhagen" if stage_name == "Group stage" else "Rotterdam Ahoy"
            if tournament == "BLAST Rivals Spring 2026" and stage_name == "Playoffs":
                venue = "Dickies Arena"
            if tournament == "ESL Pro League Season 24" and stage_name == "Playoffs":
                venue = "Spodek Arena"
            if tournament == "FISSURE PLAYGROUND 2 — CS" and stage_name == "Playoffs":
                venue = "Belgrade Arena"
            if tournament == "XSE Pro League 2026":
                venue = "Canton Fair Complex Friendship Hall" if stage_name == "Group stage" else "South China Agricultural University Gym"
            if tournament == "Esports World Cup 2025 по CS2":
                notes += " The knockout rounds overlap on calendar dates, so Playoffs is intentionally not split into rounds."
            stages.append(dict(stage_id=sid, tournament=tournament, stage_name=stage_name,
                               stage_start_date=start, stage_end_date_inclusive=end,
                               venue_type=venue_type, venue_name=venue, city_country=city,
                               map_pool_id=pool_id, maps_available=map_pool,
                               map_pool_evidence=pool_status, patch_version="unknown",
                               source_urls=source,
                               stage_date_evidence="source_checked" if tournament in source_checked_stages else "date_gap_inferred",
                               review_status="provisional_needs_match_level_review",
                               notes=notes))

    by_event = defaultdict(list)
    for stage in stages:
        by_event[stage["tournament"]].append(stage)
    for row in series:
        tournament, match_day = row["tournament"], row["datetime"][:10]
        candidates = [stage for stage in by_event[tournament]
                      if stage["stage_start_date"] <= match_day <= stage["stage_end_date_inclusive"]]
        assert len(candidates) == 1, (row["match_id"], tournament, match_day, candidates)
        stage = candidates[0]
        mapping.append(dict(match_id=row["match_id"], stage_id=stage["stage_id"],
                            tournament=tournament, datetime_source=row["datetime"],
                            assignment_basis="event_stage_date_window"))

    assert len({row["match_id"] for row in mapping}) == len(series)
    assert len({row["stage_id"] for row in stages}) == len(stages)
    assert set(row["stage_id"] for row in mapping) == set(row["stage_id"] for row in stages)
    for filename, rows in (("event_stage_metadata.csv", stages), ("match_stage_mapping.csv", mapping)):
        with (OUT / filename).open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    print(f"Wrote {len(stages)} stage rows and {len(mapping)} unique match mappings across {len(names)} tournaments")
    print("Matches by stage:", dict(sorted(Counter(row["stage_id"].rsplit("_", 1)[-1] for row in mapping).items())))


if __name__ == "__main__":
    main()
