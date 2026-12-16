"""Lineup Stats files: site/data/{season}/lineups/{slug}.json + lineup-index.json.

Turns build_lineups.py's eight combo CSVs (1/2/3/5-man × overall/conference)
into one small JSON per team, keeping combos above a possession floor that
scales with how far into the season we are.
"""

import json
import os

import pandas as pd

from hoglib.io import sanitize_for_json, slugify
from hoglib.season import scaled_min_possessions

COLUMNS = ["Combo", "Mins", "Avg_Poss", "NetRtg", "ORtg", "DRtg",
           "AST_100", "TOV_100", "REB_100", "STL_100", "BLK_100"]
ROUND_COLS = COLUMNS[1:]
# Minimum avg possessions for a combo to appear (to avoid tiny sample noise).
MIN_POSS_OVERALL = {"1": 100, "2": 75, "3": 75, "5": 25}
MIN_POSS_CONF    = {"1": 50,  "2": 40, "3": 40, "5": 15}
SIZES = ["1", "2", "3", "5"]


def _load(project_root, season, size, scope_label, min_avg_possessions):
    path = os.path.join(project_root, f"{size}_man_{scope_label}_stats_{season}.csv")
    if not os.path.exists(path):
        return {}
    df = pd.read_csv(path)
    df = df[df["Avg_Poss"] >= min_avg_possessions].copy()
    cols = [c for c in COLUMNS if c in df.columns]
    rnd = [c for c in ROUND_COLS if c in df.columns]
    df[rnd] = df[rnd].round(1)
    return {str(team): group[cols].sort_values("NetRtg", ascending=False).to_dict("records")
            for team, group in df.groupby("Team")}


def write_lineup_files(season_dir, season, project_root, most_games_played, meta):
    """Write lineups/{slug}.json for every team plus lineup-index.json. Returns {team: slug}."""
    overall, conf, teams = {}, {}, set()
    for size in SIZES:
        overall[size] = _load(project_root, season, size, "overall",
                              scaled_min_possessions(MIN_POSS_OVERALL[size], most_games_played))
        conf[size] = _load(project_root, season, size, "conference",
                           scaled_min_possessions(MIN_POSS_CONF[size], most_games_played))
        teams |= set(overall[size])
        print(f"  {size}-man overall:     {sum(len(v) for v in overall[size].values()):5d} combos, "
              f"{len(overall[size])} teams")
        print(f"  {size}-man conference:  {sum(len(v) for v in conf[size].values()):5d} combos, "
              f"{len(conf[size])} teams")

    out_dir = os.path.join(season_dir, "lineups")
    os.makedirs(out_dir, exist_ok=True)
    slugs = {}
    for team in sorted(teams):
        slug = slugify(team)
        slugs[team] = slug
        data = {"team": team,
                "overall": {s: overall[s].get(team, []) for s in SIZES},
                "conf":    {s: conf[s].get(team, [])    for s in SIZES}}
        with open(os.path.join(out_dir, f"{slug}.json"), "w") as handle:
            handle.write(json.dumps(sanitize_for_json(data), separators=(",", ":")))
    print(f"  lineup files:          {len(slugs):5d} teams → lineups/{{slug}}.json")

    with open(os.path.join(season_dir, "lineup-index.json"), "w") as handle:
        handle.write(json.dumps(sanitize_for_json({"teams": sorted(teams), "slugs": slugs, "meta": meta}),
                                separators=(",", ":")))
    return slugs
