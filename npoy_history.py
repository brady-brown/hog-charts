"""
npoy_history.py — season player stats + final regular-season AP poll, 2002–2026 (player stats from 2004),
for studying how the national player of the year is chosen.

Source: ESPN.
  - players: site.web.api.espn.com .../statistics/byathlete (season totals and
    per-game; ESPN's season includes postseason games). Earliest season: 2004.
  - poll:    sports.core.api.espn.com .../seasons/{s}/types/2/weeks/{w}/rankings/1
    (AP Top 25), last regular-season week that has one.

Raw responses are cached under raw_hogcharts/data/npoy/raw/ so a rerun makes no
requests. Writes raw_hogcharts/data/npoy/players.parquet and polls.parquet.

Run:
    python npoy_history.py            # all seasons
    python npoy_history.py 2011 2012  # some seasons
"""
import json
import os
import re
import sys
import time
import urllib.request

import pandas as pd

ROOT = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(ROOT, "raw_hogcharts", "data", "npoy")
RAW = os.path.join(OUT, "raw")
SEASONS = range(2002, 2027)
FIRST_LEADERBOARD = 2004   # byathlete has nothing earlier; polls + rosters go back to 2002
LEAGUE = "basketball/mens-college-basketball"
STATS_URL = ("https://site.web.api.espn.com/apis/common/v3/sports/" + LEAGUE +
             "/statistics/byathlete?season={s}&seasontype=2&limit={n}&page={p}{sort}")
SORTED = "&sort=offensive.points:desc"
CORE = "https://sports.core.api.espn.com/v2/sports/basketball/leagues/mens-college-basketball"


def fetch(url, cache_name, valid=lambda d: True):
    path = os.path.join(RAW, cache_name)
    if os.path.exists(path):
        with open(path) as fh:
            return json.load(fh)
    for attempt in range(4):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=30) as resp:
                data = json.load(resp)
            if not valid(data):
                raise ValueError("incomplete response")
            break
        except Exception as exc:
            if attempt == 3 or getattr(exc, "code", None) == 404:   # 404 = not there, don't wait
                raise
            print(f"    retry {url}: {exc}")
            time.sleep(5 * (attempt + 1))
    with open(path, "w") as fh:
        json.dump(data, fh)
    time.sleep(0.4)
    return data


def season_players(season):
    """Every player's season line. Default-order 1,000-row pages are fastest; in some
    seasons (2015, 2017) one bad record makes ESPN return an empty page, so those are
    re-read sorted by points, and a page that still fails is re-read in 50-row chunks.
    A chunk that fails even then is reported as a gap (rows missing), never hidden."""
    if season < FIRST_LEADERBOARD:
        return pd.DataFrame()
    try:
        return _read_pages(season, 1000, "", f"players_{season}_p{{p}}.json")
    except Exception as exc:
        print(f"    {season}: default order failed ({exc}); reading sorted by points")
    rows, gaps, page = [], [], 1
    while True:
        try:
            d = _page(season, 1000, page, SORTED, f"players_{season}_pts_p{page}.json")
        except Exception:
            d = None
            for chunk in range(20 * (page - 1) + 1, 20 * page + 1):     # the same rows, 50 at a time
                try:
                    c = _page(season, 50, chunk, SORTED, f"players_{season}_pts_n50_p{chunk}.json")
                except Exception:
                    # one row at a time, so only the broken record itself is lost
                    for row in range((chunk - 1) * 50 + 1, chunk * 50 + 1):
                        try:
                            rows += _rows(season, _page(season, 1, row, SORTED,
                                                        f"players_{season}_pts_n1_p{row}.json"))
                        except Exception:
                            gaps.append(row)
                    continue
                rows += _rows(season, c)
                d = c
                if chunk >= c.get("pagination", {}).get("pages", 0):
                    break
            if d is None:
                raise
            if page * 1000 >= d["pagination"]["count"]:
                break
            page += 1
            continue
        rows += _rows(season, d)
        if page >= d.get("pagination", {}).get("pages", 1):
            break
        page += 1
    for start in gaps:
        print(f"    {season}: GAP — row {start} (by total points) unavailable from ESPN")
    return pd.DataFrame(rows)


def _page(season, per_page, page, sort, cache_name):
    return fetch(STATS_URL.format(s=season, n=per_page, p=page, sort=sort), cache_name,
                 valid=lambda d: bool(d.get("athletes")))


def _read_pages(season, per_page, sort, cache_pattern):
    rows, page = [], 1
    while True:
        d = _page(season, per_page, page, sort, cache_pattern.format(p=page))
        rows += _rows(season, d)
        if page >= d.get("pagination", {}).get("pages", 1):
            return pd.DataFrame(rows)
        page += 1


def _rows(season, d):
    names = {c["name"]: c["names"] for c in d.get("categories", [])}
    out = []
    for a in d.get("athletes", []):
        ath = a["athlete"]
        row = {"season": season, "athlete_id": int(ath["id"]), "name": ath.get("displayName"),
               "team_id": int(ath["teamId"]) if ath.get("teamId") else None,
               "team": ath.get("teamShortName"), "team_name": ath.get("teamName"),
               "pos": (ath.get("position") or {}).get("abbreviation")}
        for cat in a["categories"]:
            for key, val in zip(names.get(cat["name"], []), cat.get("totals", [])):
                try:
                    row[key] = float(val)
                except (TypeError, ValueError):
                    row[key] = None
        out.append(row)
    return out


def final_poll(season):
    """AP Top 25 from the last regular-season week that has one."""
    weeks = fetch(f"{CORE}/seasons/{season}/types/2/weeks?limit=50", f"weeks_{season}.json")
    numbers = sorted(int(re.search(r"/weeks/(\d+)", w["$ref"]).group(1)) for w in weeks.get("items", []))
    for week in reversed(numbers):
        try:
            d = fetch(f"{CORE}/seasons/{season}/types/2/weeks/{week}/rankings/1",
                      f"poll_{season}_w{week}.json")
        except Exception:
            continue
        ranks = d.get("ranks") or []
        if not ranks:
            continue
        return pd.DataFrame([{
            "season": season, "week": week, "poll": d.get("shortName") or d.get("name"),
            "ap_rank": int(r["current"]),
            "team_id": int(re.search(r"/teams/(\d+)", r["team"]["$ref"]).group(1)),
            "points": r.get("points"), "first_place": r.get("firstPlaceVotes"),
            "record": r.get("recordSummary"),
        } for r in ranks])
    return pd.DataFrame()


def main():
    os.makedirs(RAW, exist_ok=True)
    seasons = [int(a) for a in sys.argv[1:]] or list(SEASONS)
    players, polls = [], []
    for season in seasons:
        p = season_players(season)
        q = final_poll(season)
        print(f"  {season}: {len(p):,} players · poll week {q['week'].iloc[0] if len(q) else '—'} "
              f"({len(q)} teams)", flush=True)
        players.append(p)
        polls.append(q)
    for name, frames in (("players", players), ("polls", polls)):
        path = os.path.join(OUT, f"{name}.parquet")
        new = pd.concat(frames, ignore_index=True)
        if os.path.exists(path):   # a partial rerun replaces only its seasons
            old = pd.read_parquet(path)
            new = pd.concat([old[~old["season"].isin(seasons)], new], ignore_index=True)
        new.sort_values("season").to_parquet(path, index=False)
    print(f"Wrote {OUT}/players.parquet and polls.parquet")


if __name__ == "__main__":
    main()
