"""
Concerts at the venues whose subway station shows the crowd, January 2023 to December 2026.

    python download_concerts.py

Writes concerts.csv, in the shape of events.csv plus the Wikipedia page each date
came from. The dates are read from the tables on Wikipedia's tour pages, which
are right but far from complete: in 2023-25 they cover 79 of Barclays Center's
214 big late crowds with no game on. There are no start times, so every show counts as 8 pm.
Madison Square Garden and smaller halls were tried and left out: their crowds
don't stand out at the station, or there are too few dates to tell. Yankee
Stadium had two concerts in 2023 and none in 2025 to check on.
Text on Wikipedia is under CC BY-SA 4.0.
"""
import json
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
API = "https://en.wikipedia.org/w/api.php?"
VENUES = {"Barclays Center": "Barclays Center", "Citi Field": "Citi Field",
          "Forest Hills Stadium": "Forest Hills (?:Tennis )?Stadium"}
# en.wikipedia.org/wiki/Governors_Ball_Music_Festival; at Flushing Meadows since 2023
GOVERNORS_BALL = [("2023-06-09", "2023-06-11"), ("2024-06-07", "2024-06-09"), ("2025-06-06", "2025-06-08"), ("2026-06-05", "2026-06-07")]
MONTHS = "January|February|March|April|May|June|July|August|September|October|November|December"
HEADING = r"^=+.*?=+\s*$|^;.*$"


def get(query):
    """One request at a time, waiting as long as Wikipedia asks."""
    for _ in range(6):
        time.sleep(1.5)
        try:
            request = urllib.request.Request(API + urllib.parse.urlencode(query), headers={"User-Agent": "concert-dates-research/0.2 (personal project)"})
            with urllib.request.urlopen(request, timeout=60) as r:
                out = json.load(r)
            if "error" not in out:
                return out
            time.sleep(8)
        except urllib.error.HTTPError as e:
            time.sleep(min(int(e.headers.get("retry-after") or 30), 120) + 2)
        except (urllib.error.URLError, TimeoutError):
            time.sleep(8)
    raise SystemExit(f"Wikipedia didn't answer: {query['gsrsearch']}")


def tour_pages(venue):
    """{title: wikitext} for tour pages that name the venue and a year from 2023 to 2026."""
    query = dict(action="query", generator="search", gsrsearch=f'insource:"{venue}" insource:/202[3-6]/ intitle:tour', gsrlimit=50,
                 prop="revisions", rvprop="content", rvslots="main", format="json", formatversion=2, maxlag=5)
    pages, offset = {}, 0
    while offset is not None:
        more, following = {}, None
        while more is not None:
            r = get({**query, "gsroffset": offset, **more})
            for p in r.get("query", {}).get("pages", []):
                if p.get("revisions"):
                    pages[p["title"]] = p["revisions"][0]["slots"]["main"]["content"]
            go_on = r.get("continue", {})
            following = go_on.get("gsroffset", following)
            more = go_on if "rvcontinue" in go_on else None  # the rest of this batch's text
        offset = following
    return pages


def clean(text):
    text = re.sub(r"<!--.*?-->|<ref[^>]*/>|<ref.*?</ref>", "", text, flags=re.S)
    text = re.sub(r"\{\{(?:dts|start date|date)\|(\d{4})\|(0?[1-9]|1[0-2])\|(\d{1,2})[^}]*\}\}",
                  lambda m: f"{MONTHS.split('|')[int(m[2]) - 1]} {int(m[3])}, {m[1]}", text, flags=re.I)
    text = re.sub(r"\[\[(?:[^\]|]*\|)?([^\]]*)\]\]", r"\1", text)
    for _ in range(3):  # templates can nest
        text = re.sub(r"\{\{(?:nowrap|small|abbr|nobr|center)\|([^{}|]*)[^{}]*\}\}", r"\1", text, flags=re.I)
        text = re.sub(r"\{\{(?!\|)[^{}]*\}\}", "", text)
    return re.sub(r"<br ?/?>", " ", text)


def grid(body):
    """A wiki table as rows of text, with cells that span rows or columns repeated."""
    rows, row = [], []
    for line in body.split("\n")[1:]:
        if line.startswith("|-"):
            rows.append(row)
            row = []
        elif line.startswith(("|", "!")) and not line.startswith("|+"):
            row += re.split(r"\|\||!!" if line[0] == "!" else r"\|\|", line[1:])
        elif row:
            row[-1] += " " + line
    out, down = [], {}  # down: column -> (text, rows still to fill)
    for row in [r for r in rows + [row] if r]:
        cells, column = [], 0
        while row or column in down:
            if column in down:
                text, left = down.pop(column)
                cells.append(text)
                if left > 1:
                    down[column] = (text, left - 1)
                column += 1
                continue
            style, bar, text = row.pop(0).partition("|")
            if not bar or not re.search(r"span|style|scope|align|class|width|data-sort", style):
                style, text = "", style + bar + text
            tall, wide = (int((re.search(rf'{k}span\s*=\s*"?\s*(\d+)', style) or [0, 1])[1]) for k in ("row", "col"))
            text = " ".join(re.sub("<[^>]+>|'''?", "", text).split())
            for _ in range(min(wide, 15)):
                cells.append(text)
                if tall > 1:
                    down[column] = (text, tall - 1)
                column += 1
        out.append(cells)
    return out


def shows(text):
    """(date, venue) for each show in 2023-26 that wasn't cancelled."""
    text = clean(text)
    for table in re.finditer(r"^[:* ]*\{\|(.*?)^\s*\|\}", text, flags=re.S | re.M):
        rows = grid(table[1])
        heading = " ".join(re.findall(HEADING, text[max(0, table.start() - 300):table.start()], flags=re.M)[-1:])
        label = " ".join(re.findall(r"^\|\+(.*)$", table[1], flags=re.M) + (rows[0] if rows else []))
        if re.search("cancel", label + heading, re.I):
            continue
        years = set(re.findall(r"\b20[012]\d\b", label)) or set(re.findall(r"\b20[012]\d\b", heading))
        for row in rows:
            line = " | ".join(row)
            when = re.search(rf"\b(?P<m>{MONTHS}) (?P<d>\d{{1,2}})\b(?:, (?P<y>20\d\d))?", line) or \
                re.search(rf"\b(?P<d>\d{{1,2}}) (?P<m>{MONTHS})\b(?:,? (?P<y>20\d\d))?", line)
            if not when or "cancel" in line.lower():
                continue
            year = when["y"] or (min(years) if len(years) == 1 else None)
            date = pd.to_datetime(f"{when['m']} {when['d']}, {year}", errors="coerce") if year else pd.NaT
            if pd.notna(date) and 2023 <= date.year <= 2026:
                yield from ((date, v) for v, name in VENUES.items() if re.search(name, line))


def main():
    pages = {}
    for venue in (*VENUES, "Forest Hills Tennis Stadium"):
        pages.update(tour_pages(venue))
        print(venue, "|", len(pages), "pages so far", flush=True)
    found = [(date, venue, "concert", title) for title, text in pages.items() for date, venue in shows(text)]
    found += [(d, "Governors Ball", "festival", "Governors Ball Music Festival") for a, b in GOVERNORS_BALL for d in pd.date_range(a, b)]
    e = pd.DataFrame(found, columns=["start", "venue", "sport", "page"]).sort_values(["start", "venue", "page"]).drop_duplicates(["start", "venue"])
    e["start"] += pd.Timedelta(hours=20)
    e["playoff"], e["played"] = False, True
    e[["start", "venue", "sport", "playoff", "played", "page"]].to_csv(f"{HERE}/concerts.csv", index=False)
    print(len(e), "nights\n", e.groupby(["venue", e.start.dt.year]).size().unstack(fill_value=0))


if __name__ == "__main__":
    main()
