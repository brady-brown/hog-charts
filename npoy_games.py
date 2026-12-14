"""
npoy_games.py — every regular-season D-I game score, 2002–2026, from ESPN's
scoreboard (conference tournaments included: ESPN tags them regular season).

Feeds the NPOY model's team-strength test: a schedule-adjusted margin rating
per team-season, to compare with win %.

Writes raw_hogcharts/data/npoy/games.parquet. Each day is cached compactly in
raw_hogcharts/data/npoy/raw/games/{YYYYMMDD}.json (the full scoreboard JSON is
too big to keep).

Run:  python npoy_games.py [seasons...]
"""
import json
import os
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta

import pandas as pd

from npoy_history import OUT, RAW, SEASONS

URL = ("https://site.api.espn.com/apis/site/v2/sports/basketball/mens-college-basketball/"
       "scoreboard?dates={d}&groups=50&limit=500")
DAYS = os.path.join(RAW, "games")
WORKERS = 4


def day_games(day):
    path = os.path.join(DAYS, f"{day:%Y%m%d}.json")
    if os.path.exists(path):
        with open(path) as fh:
            return json.load(fh)
    for attempt in range(4):
        try:
            req = urllib.request.Request(URL.format(d=f"{day:%Y%m%d}"), headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=30) as resp:
                data = json.load(resp)
            break
        except Exception:
            if attempt == 3:
                raise
            time.sleep(5 * (attempt + 1))
    games = []
    for ev in data.get("events", []):
        if (ev.get("season") or {}).get("type") != 2:
            continue
        comp = ev["competitions"][0]
        if not comp["status"]["type"].get("completed"):
            continue
        side = {t["homeAway"]: t for t in comp["competitors"]}
        if set(side) != {"home", "away"}:
            continue
        try:
            games.append({"event_id": int(ev["id"]), "season": ev["season"]["year"], "date": f"{day:%Y-%m-%d}",
                          "home_id": int(side["home"]["team"]["id"]), "away_id": int(side["away"]["team"]["id"]),
                          "home_pts": int(side["home"]["score"]), "away_pts": int(side["away"]["score"]),
                          "neutral": bool(comp.get("neutralSite"))})
        except (KeyError, ValueError, TypeError):
            continue
    if day < date.today() - timedelta(days=2):    # recent days can still change: don't cache them
        with open(path, "w") as fh:
            json.dump(games, fh)
    time.sleep(0.3)
    return games


def season_days(season):
    d, end = date(season - 1, 11, 1), min(date(season, 3, 22), date.today() - timedelta(days=1))
    while d <= end:
        yield d
        d += timedelta(days=1)


def main():
    os.makedirs(DAYS, exist_ok=True)
    seasons = [int(a) for a in sys.argv[1:]] or list(SEASONS)
    rows = []
    for season in seasons:
        with ThreadPoolExecutor(WORKERS) as pool:
            got = [g for day in pool.map(day_games, season_days(season)) for g in day]
        g = pd.DataFrame(got)
        g = g[g["season"] == season].drop_duplicates("event_id") if len(g) else g
        print(f"  {season}: {len(g)} games, {pd.concat([g.home_id, g.away_id]).nunique() if len(g) else 0} teams",
              flush=True)
        rows.append(g)
    new = pd.concat(rows, ignore_index=True)
    path = os.path.join(OUT, "games.parquet")
    if os.path.exists(path):
        old = pd.read_parquet(path)
        new = pd.concat([old[~old["season"].isin(seasons)], new], ignore_index=True)
    new.sort_values(["season", "date"]).to_parquet(path, index=False)
    print(f"Wrote {path}")


if __name__ == "__main__":
    main()
