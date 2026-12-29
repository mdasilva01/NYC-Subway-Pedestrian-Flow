"""
New York home games by subway station, January 2023 to December 2026.

    python download_events.py

Writes events.csv: local start time, venue, sport, whether it is a playoff game
(known only days ahead) and whether it was played as scheduled. Schedules come
from the public MLB, NHL and ESPN feeds. US Open days are listed here: 2026
from the tournament's announcement, earlier years checked against crowds at
Mets-Willets Point.
"""
import json
import os
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "events.csv")
ESPN = "https://site.api.espn.com/apis/site/v2/sports"
VENUES = ("Citi Field", "Yankee Stadium", "Madison Square Garden", "Barclays Center")
US_OPEN = [("2023-08-28", "2023-09-10"), ("2024-08-26", "2024-09-08"), ("2025-08-24", "2025-09-07"), ("2026-08-30", "2026-09-13")]
FAN_WEEK = [("2023-08-22", "2023-08-27"), ("2024-08-19", "2024-08-25"), ("2025-08-18", "2025-08-23"), ("2026-08-23", "2026-08-29")]


def get(url):
    request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(request, timeout=60) as r:
        return json.load(r)


def baseball(team, year):
    url = (f"https://statsapi.mlb.com/api/v1/schedule?sportId=1&teamId={team}&startDate={year}-01-01"
           f"&endDate={year}-12-31&gameType=R,F,D,L,W")
    return [(g["gameDate"], g["venue"]["name"], "baseball", g["gameType"] != "R", g["status"]["detailedState"] not in ("Postponed", "Cancelled"))
            for d in get(url)["dates"] for g in d["games"] if g["teams"]["home"]["team"]["id"] == team]


def hockey(season):
    return [(g["startTimeUTC"], g["venue"]["default"], "hockey", g["gameType"] == 3, True)
            for g in get(f"https://api-web.nhle.com/v1/club-schedule-season/NYR/{season}")["games"] if g["homeTeam"]["abbrev"] == "NYR"]


def espn(sport, league, team, season, part):
    out = []
    for e in get(f"{ESPN}/{league}/teams/{team}/schedule?season={season}&seasontype={part}").get("events", []):
        c = e["competitions"][0]
        state = c.get("status", {}).get("type", {}).get("name", "")
        out.append((e["date"], c.get("venue", {}).get("fullName"), sport, part == 3, state not in ("STATUS_POSTPONED", "STATUS_CANCELED")))
    return out


def main():
    jobs = [(baseball, t, y) for t in (121, 147) for y in range(2023, 2027)]
    jobs += [(hockey, f"{y}{y + 1}") for y in range(2022, 2027)]
    jobs += [(espn, "basketball", "basketball/nba", t, y, p) for t in ("ny", "bkn") for y in range(2023, 2028) for p in (2, 3)]
    jobs += [(espn, "basketball", "basketball/wnba", "ny", y, p) for y in range(2023, 2027) for p in (2, 3)]
    jobs += [(espn, "soccer", "soccer/usa.1", "17606", y, 1) for y in range(2023, 2027)]
    with ThreadPoolExecutor(6) as pool:
        rows = [r for part in pool.map(lambda j: j[0](*j[1:]), jobs) for r in part]
    e = pd.DataFrame(rows, columns=["start", "venue", "sport", "playoff", "played"])
    e = e[e.venue.isin(VENUES)]  # drops games moved elsewhere, and away games
    e.start = pd.to_datetime(e.start, utc=True, format="ISO8601").dt.tz_convert("America/New_York").dt.tz_localize(None)
    tennis = [(d + pd.Timedelta(hours=11), "US Open", sport, False, True) for sport, weeks in (("tennis", US_OPEN), ("fan week", FAN_WEEK))
              for a, b in weeks for d in pd.date_range(a, b)]
    e = pd.concat([e, pd.DataFrame(tennis, columns=e.columns)])
    e = e[(e.start >= "2023-01-01") & (e.start < "2027-01-01")].drop_duplicates().sort_values(["start", "venue"])
    e.to_csv(OUT, index=False)
    print(len(e), "events\n", e.groupby(["venue", "sport", e.start.dt.year]).size().unstack(fill_value=0))
    print("playoff", int(e.playoff.sum()), "not played", int((~e.played).sum()))


if __name__ == "__main__":
    main()
