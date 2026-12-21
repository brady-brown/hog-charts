"""Each team's Net rating before and after every game:
site/data/{season}/splits/rating-log.json (the team page's Résumé tab).

The Team Stats rating is re-solved as of every date with games, so a game's
change is what our own ratings did: the Net going into that day against the Net
once the day's games are in. Same method as the live table (build_player_stats.py
build_scope_net_ratings): D-I games only, faded from last season's rating over a
team's first PRIOR_FADE_GAMES games. Past seasons use it too — without the fade,
a team's first few games would each swing it by 20+ points.

Layout: {"games": [[home_before, home_after, away_before, away_after], ...]},
one row per game, in team-games.json's order. null = no box stats to rate.

solve() is calculate_adjusted_efficiency (predictor.py) on arrays, since it runs
once per date; the two must stay in step.
"""

import json
import os

import numpy as np
import pandas as pd

from hoglib import feeds
from predictor import calculate_efficiency

PRIOR_FADE_GAMES = 5      # build_player_stats.py
ITERATIONS = 10           # calculate_adjusted_efficiency's default
INPUT_COLUMNS = ["team_score", "opponent_team_score", "field_goals_attempted",
                 "free_throws_attempted", "offensive_rebounds", "turnovers"]


def _numeric(box, season):
    box = box.copy()
    box["season"] = season
    for col in INPUT_COLUMNS:
        box[col] = pd.to_numeric(box[col], errors="coerce").fillna(0)
    for col in ("team_id", "opponent_team_id"):
        box[col] = pd.to_numeric(box[col], errors="coerce")
    box = box.dropna(subset=["team_id", "opponent_team_id"])
    return box.astype({"team_id": int, "opponent_team_id": int})


def solve(games, prior=None):
    """Opponent-adjusted (off, def) per team_id. With prior ({team_id: (off, def)}),
    opponents and the result are faded from last season, as on Team Stats."""
    start = calculate_efficiency(games).set_index("team_id")[["off_eff", "def_eff"]]
    teams = start.index.to_numpy()
    at = {t: i for i, t in enumerate(teams)}
    n = len(teams)
    # One extra slot (index n) rates an opponent with no rating of its own at 100.
    ratings = np.vstack([start.to_numpy(float), [100.0, 100.0]])
    me = games["team_id"].map(at).fillna(-1).astype(int).to_numpy()
    opp = games["opponent_team_id"].map(at).fillna(n).astype(int).to_numpy()
    poss = (games["field_goals_attempted"] + 0.44 * games["free_throws_attempted"]
            - games["offensive_rebounds"] + games["turnovers"]).to_numpy(float)
    keep = (poss > 0) & (me >= 0)

    share = np.ones(n + 1)
    prior_ratings = np.full((n + 1, 2), 100.0)
    if prior is not None:
        played = games.groupby("team_id").size()
        share[:n] = np.minimum(1.0, played.reindex(teams, fill_value=0).to_numpy() / PRIOR_FADE_GAMES)
        share[n] = 0.0
        for team, i in at.items():
            prior_ratings[i] = prior.get(team, (100.0, 100.0))
    fade = share[:, None]

    me, opp, poss = me[keep], opp[keep], poss[keep]
    off = games["team_score"].to_numpy(float)[keep] / poss * 100
    deff = games["opponent_team_score"].to_numpy(float)[keep] / poss * 100
    count = np.bincount(me, minlength=n).astype(float)
    count[count == 0] = np.nan                       # no usable game: no rating
    for _ in range(ITERATIONS):
        rated = fade * ratings + (1 - fade) * prior_ratings
        rated = np.where(np.isnan(rated), 100.0, rated)
        ratings[:n, 0] = np.bincount(me, off + 100 - rated[opp, 1], minlength=n) / count
        ratings[:n, 1] = np.bincount(me, deff + 100 - rated[opp, 0], minlength=n) / count
    final = fade * ratings + (1 - fade) * prior_ratings if prior is not None else ratings
    return {int(t): (final[i, 0], final[i, 1]) for t, i in at.items() if not np.isnan(final[i, 0])}


def prior_ratings(season):
    """Last season's ratings, solved the way build_player_stats.prior_season_ratings does."""
    return solve(_numeric(feeds.load_team_box_numpy(season - 1), season - 1))


def ratings_by_date(team_box, d1, prior):
    """Yields (date, {team_id: net}) after each date's games, oldest first."""
    box = team_box[team_box["season_type"].isin([2, 3])]
    box = _numeric(box, 0)
    box = box[box["team_id"].isin(d1) & box["opponent_team_id"].isin(d1)]
    day = pd.to_datetime(box["game_date"]).dt.strftime("%Y-%m-%d")
    for date in sorted(day.unique()):
        yield date, {t: o - d for t, (o, d) in solve(box[day <= date], prior).items()}


def write_rating_log(season_dir, season, team_games, team_box):
    """team_games: write_team_games' result (or team-games.json, loaded)."""
    if not team_games:
        return None
    with open(os.path.join(season_dir, "team-stats-all.json")) as handle:
        d1 = {t["team_id"] for t in json.load(handle)["team_stats"]}
    prior = prior_ratings(season)
    start = {t: o - d for t, (o, d) in prior.items()}

    by_date = {}
    for i, row in enumerate(team_games["games"]):
        by_date.setdefault(team_games["dates"][row[0]], []).append((i, row[2], row[3]))
    out = [[None] * 4 for _ in team_games["games"]]
    before = {}
    for date, after in ratings_by_date(team_box, d1, prior):
        for i, home, away in by_date.get(date, []):
            for side, team in enumerate((home, away)):
                if team in after:
                    was = before.get(team, start.get(team, 0.0))
                    out[i][side * 2:side * 2 + 2] = [round(float(was), 1), round(float(after[team]), 1)]
        before = after
    path = os.path.join(season_dir, "splits", "rating-log.json")
    with open(path, "w") as handle:
        handle.write(json.dumps({"games": out}, separators=(",", ":"), allow_nan=False))
    print(f"  splits/rating-log.json  — {len(out):,} games")
    return before
