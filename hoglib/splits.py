"""Team game box scores for the Team Stats custom splits:
site/data/{season}/splits/team-games.json.

The page filters these games (date range, last N, venue, quadrant, game type)
and rates teams in the browser (site/js/split-engine.js), so any split can be
asked for without a build. Only D-I vs D-I games with both box scores are kept —
the same games the opponent-adjusted ratings use.

Layout (keep in step with split-engine.js):
    {"season": 2027, "dates": ["2026-11-03", ...],
     "stats": ["pts", "fgm", ...],            # per side, in this order
     "games": [[date_index, flags, home_id, away_id, *home_stats, *away_stats], ...],
     "ids":   ["401...", ...]}                # ESPN game id per game (Lineup Builder joins on it)
flags: 1 = neutral site, 2 = conference game, 4 = postseason (conference tourney
or NCAA/NIT etc.). "home"/"away" are ESPN's labels; at a neutral site they only
name the sides.

site/data/{season}/splits/player-games.json — every player line in those games
(the Player Stats custom scope):
    {"stats": ["min", "pts", ...],
     "rows": [[game_index, side, athlete_id, *stats], ...]}
game_index points into team-games.json's "games"; side 0 = that game's home team,
1 = away. Rows under 1 minute are dropped, as in build_player_stats.py. In the
After the box stats come shots by kind (hoglib/shot_types.py: rma/rmm rim attempts/
makes, mda/mdm mid, tda/tdm three, asm assisted makes, and d2n/d2s/d3n/d3s shot
distances in seasons with shot locations). In the live season the stats end with "pm" (+/- in that game; null = incomplete stints).
"""

import json
import os

import pandas as pd

from hoglib.scopes import game_id_sets, neutral_game_ids

# Box columns per side (team box feed names), in payload order.
STATS = [("pts", "team_score"), ("fgm", "field_goals_made"), ("fga", "field_goals_attempted"),
         ("tpm", "three_point_field_goals_made"), ("tpa", "three_point_field_goals_attempted"),
         ("ftm", "free_throws_made"), ("fta", "free_throws_attempted"),
         ("orb", "offensive_rebounds"), ("drb", "defensive_rebounds"), ("trb", "total_rebounds"),
         ("ast", "assists"), ("stl", "steals"), ("blk", "blocks"), ("tov", "turnovers")]

NEUTRAL, CONFERENCE, POSTSEASON = 1, 2, 4

# Player box columns, in payload order.
PLAYER_STATS = [("min", "minutes"), ("pts", "points"), ("fgm", "field_goals_made"),
                ("fga", "field_goals_attempted"), ("tpm", "three_point_field_goals_made"),
                ("tpa", "three_point_field_goals_attempted"), ("ftm", "free_throws_made"),
                ("fta", "free_throws_attempted"), ("orb", "offensive_rebounds"),
                ("drb", "defensive_rebounds"), ("reb", "rebounds"), ("ast", "assists"),
                ("stl", "steals"), ("blk", "blocks"), ("tov", "turnovers"), ("pf", "fouls")]
MIN_MINUTES = 1.0


def write_team_games(season_dir, season, team_box, schedule):
    stats_path = os.path.join(season_dir, "team-stats-all.json")
    if not os.path.exists(stats_path):
        print("  splits/team-games.json  — no team-stats-all.json yet, skipped")
        return None
    with open(stats_path) as handle:
        d1 = {t["team_id"] for t in json.load(handle)["team_stats"]}

    scopes = game_id_sets(schedule)
    neutral = neutral_game_ids(schedule)
    box = team_box[team_box["season_type"].isin([2, 3])].copy()
    box["game_id"] = box["game_id"].astype(int)
    box["team_id"] = pd.to_numeric(box["team_id"], errors="coerce")
    box = box.dropna(subset=["team_id"])
    box["team_id"] = box["team_id"].astype(int)
    box = box[box["game_id"].isin(scopes.all) & box["team_id"].isin(d1)]
    for _, col in STATS:
        box[col] = pd.to_numeric(box[col], errors="coerce")
    box = box.dropna(subset=[col for _, col in STATS])          # a final score with no box stats
    box = box.drop_duplicates(["game_id", "team_id"])

    home = box[box["team_home_away"] == "home"].set_index("game_id")
    away = box[box["team_home_away"] == "away"].set_index("game_id")
    both = home.index.intersection(away.index)
    home, away = home.loc[both], away.loc[both]
    dates = sorted(pd.to_datetime(home["game_date"]).dt.strftime("%Y-%m-%d").unique())
    date_index = {d: i for i, d in enumerate(dates)}

    games, order = [], []
    for gid in sorted(both, key=lambda g: (str(home.at[g, "game_date"]), g)):
        h, a = home.loc[gid], away.loc[gid]
        flags = ((NEUTRAL if gid in neutral else 0)
                 | (CONFERENCE if gid in scopes.conf_competition else 0)
                 | (POSTSEASON if gid in scopes.post else 0))
        day = pd.Timestamp(h["game_date"]).strftime("%Y-%m-%d")
        order.append((int(gid), int(h["team_id"]), int(a["team_id"])))
        games.append([date_index[day], flags, int(h["team_id"]), int(a["team_id"]),
                      *[int(h[col]) for _, col in STATS], *[int(a[col]) for _, col in STATS]])

    out = {"season": season, "dates": dates, "stats": [k for k, _ in STATS], "games": games,
           "ids": [str(gid) for gid, _, _ in order]}
    os.makedirs(os.path.join(season_dir, "splits"), exist_ok=True)
    with open(os.path.join(season_dir, "splits", "team-games.json"), "w") as handle:
        handle.write(json.dumps(out, separators=(",", ":")))
    print(f"  splits/team-games.json  — {len(games):,} games, {dates[0] if dates else '-'} → {dates[-1] if dates else '-'}")
    out["order"] = order          # (game_id, home_id, away_id) per game, for write_player_games
    return out


def write_player_games(season_dir, team_games, player_box, plus_minus=None, shots=None):
    """Player lines for the games in team-games.json (pass write_team_games' result).

    plus_minus: hoglib.plusminus.player_games() frame (live season). When given, a
    "pm" stat is appended to every row — the player's +/- in that game, or null
    when the game's stints are incomplete (split-engine.js skips those games).
    shots: hoglib.shot_types.player_game_shots() result; its stats go after "pf"."""
    if not team_games:
        return None
    index = {gid: (i, home, away) for i, (gid, home, away) in enumerate(team_games["order"])}
    box = player_box.copy()
    box["game_id"] = pd.to_numeric(box["game_id"], errors="coerce")
    box["team_id"] = pd.to_numeric(box["team_id"], errors="coerce")
    box["athlete_id"] = pd.to_numeric(box["athlete_id"], errors="coerce")
    box = box.dropna(subset=["game_id", "team_id", "athlete_id"])
    box = box[box["game_id"].astype(int).isin(index)]
    for _, col in PLAYER_STATS:
        box[col] = pd.to_numeric(box[col], errors="coerce").fillna(0)
    box = box[box["minutes"] >= MIN_MINUTES].drop_duplicates(["game_id", "athlete_id"])

    pm = None
    if plus_minus is not None:
        pm = {(int(g), int(a)): int(v) for g, a, v in
              plus_minus[["game_id", "athlete_id", "pm"]].itertuples(index=False)}
    shot_names, shot_counts = shots or ([], {})
    no_shots = [0] * len(shot_names)
    rows = []
    for rec in box.itertuples(index=False):
        gi, home, away = index[int(rec.game_id)]
        tid = int(rec.team_id)
        if tid not in (home, away):
            continue
        row = [gi, 0 if tid == home else 1, int(rec.athlete_id),
               *[int(round(getattr(rec, col))) for _, col in PLAYER_STATS],
               *shot_counts.get((int(rec.game_id), int(rec.athlete_id)), no_shots)]
        if pm is not None:
            row.append(pm.get((int(rec.game_id), int(rec.athlete_id))))
        rows.append(row)
    rows.sort(key=lambda r: (r[0], r[1]))
    out = {"stats": [k for k, _ in PLAYER_STATS] + shot_names + (["pm"] if pm is not None else []), "rows": rows}
    with open(os.path.join(season_dir, "splits", "player-games.json"), "w") as handle:
        handle.write(json.dumps(out, separators=(",", ":")))
    print(f"  splits/player-games.json  — {len(rows):,} player lines")
    return out
