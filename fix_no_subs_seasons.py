"""
fix_no_subs_seasons.py — one-off: take lineup-based numbers out of 2021-2025 player stats.

ESPN's play-by-play has no substitutions for 2021-2024 (and few for 2025; see
hoglib/subs.py), so on/off was meaningless and AST/STL/BLK/rebound rates in the
Regular Season and Conference files used the wrong on-court totals. For every
player still marked advsrc "stint" this swaps in build_site.py's season estimate,
and blanks on_off for the whole season. Nothing else in the files changes.

Only the affected fields are patched because a full build_site.py rerun would
also overwrite past seasons with today's ESPN rosters.

    python fix_no_subs_seasons.py --dry-run   (report only)
    python fix_no_subs_seasons.py
"""
import json
import os
import sys

import numpy as np
import pandas as pd

from hoglib.subs import has_substitutions, update_lineup_seasons

ROOT = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(ROOT, "site", "data")
RATES = ["astp", "orbp", "drbp", "trbp", "stlp", "blkp"]
FILES = {"player-stats.json": "", "player-stats-all.json": "_all", "player-stats-conf.json": "_conf",
         "player-stats-post.json": "_post", "player-stats-nonconf.json": "_nonconf"}


def season_rates(season, suffix):
    """Same formulas as the season estimate in build_site.build_player_stats_json."""
    p = pd.read_csv(os.path.join(ROOT, f"player_stats{suffix}_{season}.csv"))
    c = pd.read_csv(os.path.join(ROOT, f"team_context{suffix}_{season}.csv"))
    team = p.groupby("team_display_name")
    tot = {k: team[k].transform("sum") for k in
           ["minutes", "field_goals_made", "offensive_rebounds", "defensive_rebounds", "rebounds"]}
    opp = p[["team_id"]].merge(c.drop_duplicates("team_id"), on="team_id", how="left")
    opp.index = p.index
    share = p["minutes"] / (tot["minutes"] / 5)
    out = pd.DataFrame({"id": p["athlete_id"], "tid": p["team_id"], "min_": p["minutes"], "pts_": p["points"]})

    def rate(count, available):
        denom = share * available
        return (100 * count / denom.where(denom > 0)).round(1)

    mates = share * tot["field_goals_made"] - p["field_goals_made"]
    out["astp"] = (100 * p["assists"] / mates.where(mates > 0)).round(1)
    out["orbp"] = rate(p["offensive_rebounds"], tot["offensive_rebounds"] + opp["opp_drb"])
    out["drbp"] = rate(p["defensive_rebounds"], tot["defensive_rebounds"] + opp["opp_orb"])
    out["trbp"] = rate(p["rebounds"], tot["rebounds"] + opp["opp_trb"])
    out["stlp"] = rate(p["steals"], opp["opp_poss"])
    out["blkp"] = rate(p["blocks"], opp["opp_fga"] - opp["opp_3pa"])
    # A few players are listed twice for one team, so totals are part of the key.
    out["min_"], out["pts_"] = out["min_"].round().astype(int), out["pts_"].round().astype(int)
    keys = ["id", "tid", "min_", "pts_"]
    return out.drop_duplicates(keys).set_index(keys).sort_index()


def main():
    dry = "--dry-run" in sys.argv
    seasons = sorted(int(d) for d in os.listdir(DATA) if d.isdigit())
    for season in seasons:
        ok = has_substitutions(season)
        if not dry:
            update_lineup_seasons(DATA, season, ok)
        if ok:
            continue
        for name, suffix in FILES.items():
            path = os.path.join(DATA, str(season), name)
            if not os.path.exists(path):
                continue
            with open(path) as handle:
                data = json.load(handle)
            est = season_rates(season, suffix)
            checked = matched = fixed = missing = onoff = 0
            for row in data["players"]:
                key = (row["id"], row["tid"], row["min"], row["pts"])
                same = key in est.index
                e = est.loc[key] if same else None
                if row.get("advsrc") == "season" and same:      # already right: must reproduce
                    checked += 1
                    matched += all(row[k] is None or (np.isfinite(e[k]) and abs(row[k] - e[k]) <= 0.11) for k in RATES)
                if row.get("advsrc") == "stint":
                    if not same:
                        missing += 1
                    for k in RATES:
                        row[k] = float(e[k]) if same and np.isfinite(e[k]) else None
                    row["advsrc"] = "season"
                    fixed += 1
                if row.get("on_off") is not None:
                    row["on_off"] = None
                    onoff += 1
            print(f"  {season} {name:<26s} formula check {matched}/{checked} | rates fixed {fixed} "
                  f"(blanked, no matching totals: {missing}) | on/off removed {onoff}")
            if checked and matched / checked < 0.99:
                sys.exit("  formulas don't reproduce the published season estimates; stopping")
            if not dry and (fixed or onoff):
                with open(path, "w") as handle:
                    handle.write(json.dumps(data, separators=(",", ":"), allow_nan=False))


if __name__ == "__main__":
    main()
