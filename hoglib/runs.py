"""Scoring runs and droughts per game: site/data/{season}/splits/runs.json
(Team Stats' Runs columns and the team page's Runs tab, via site/js/runs.js).

    run      points one team scores in a row, with none by the opponent
    drought  the longest game-clock stretch a team goes without scoring, counting
             from the opening tip and to the final buzzer; halftime doesn't break it

Layout, one row per game in team-games.json's order (null = not usable):
    {"run_min": 10, "games": [[*home, *away], ...]}
    side = [runs of run_min+, biggest run, its start, its end, longest drought, its start]
Times are seconds of game clock since the tip (2 × 20:00, then 5:00 overtimes).

Scoring order can't be read straight from the feed: the live ESPN feed isn't in
time order, and older seasons are missing some scoring plays. So each game's
events are built from its scoring plays, sorted by clock; if those don't add up to
the final score, from the changes in the running score; and if those don't either,
the game is left out. So is a game with a hole in its play-by-play: one step worth
more than MAX_STEP points, or neither team scoring for more than MAX_SILENCE.
"""

import json
import os

import numpy as np
import pandas as pd

RUN_MIN = 10
HALF, OVERTIME = 1200, 300
MAX_STEP = 4             # a four-point play
MAX_SILENCE = 6 * 60     # seconds
COLUMNS = ["game_id", "sequence_number", "period_number", "clock_minutes", "clock_seconds",
           "home_score", "away_score", "scoring_play", "score_value", "team_id"]


def _events_from_plays(elapsed, side, points):
    return [(t, p if s == 0 else 0, p if s == 1 else 0) for t, s, p in zip(elapsed, side, points) if p > 0]


def _events_from_score(elapsed, home, away):
    events, h, a = [], 0, 0
    for t, nh, na in zip(elapsed, home, away):
        up_h, up_a = max(nh - h, 0), max(na - a, 0)
        if up_h or up_a:
            events.append((t, up_h, up_a))
            h, a = h + up_h, a + up_a
    return events


def _adds_up(events, final):
    return (sum(e[1] for e in events), sum(e[2] for e in events)) == final


def _has_hole(events, length):
    times = [0] + [e[0] for e in events] + [length]
    return (any(e[1] > MAX_STEP or e[2] > MAX_STEP for e in events)
            or max(b - a for a, b in zip(times, times[1:])) > MAX_SILENCE)


def summarize(events, length):
    """[(elapsed, home points, away points)], in order → the 12-number game row."""
    out = []
    for side in (1, 2):
        other = 3 - side
        runs, best, run, start, last = 0, (0, 0, 0), 0, 0, 0
        drought = (0, 0)
        for event in events + [(length, 0, 0)]:
            t, mine, theirs = event[0], event[side], event[other]
            ended = event[0] == length and not mine and not theirs
            if mine or ended:                                    # a score, or the buzzer, ends a drought
                if t - last > drought[0]:
                    drought = (t - last, last)
                last = t
            if theirs or ended:                                  # both scoring at once ends both runs
                runs += run >= RUN_MIN
                run = 0
            elif mine:
                start = t if run == 0 else start
                run += mine
                if run > best[0]:
                    best = (run, start, t)
        out += [int(runs), *[int(v) for v in best], int(drought[0]), int(drought[1])]
    return out


def game_rows(team_games, pbp):
    """One summarize() row (or None) per game in team_games."""
    at_home, at_away = team_games["stats"].index("pts") + 4, team_games["stats"].index("pts") + 4 + len(team_games["stats"])
    games = pd.DataFrame({
        "game_id": [int(g) for g in team_games["ids"]],
        "i": range(len(team_games["ids"])),
        "home_id": [g[2] for g in team_games["games"]], "away_id": [g[3] for g in team_games["games"]],
    })
    finals = [(g[at_home], g[at_away]) for g in team_games["games"]]

    d = pbp[COLUMNS].copy()
    d["scored"] = d.pop("scoring_play").astype(str).str.lower().eq("true").to_numpy()
    for col in d.columns.drop("scored"):
        d[col] = pd.to_numeric(d[col], errors="coerce").astype("float64")
    d = d.dropna(subset=["game_id", "period_number", "clock_minutes", "clock_seconds"])
    d["game_id"] = d["game_id"].astype("int64")
    d = d.merge(games, on="game_id")
    clock = d["clock_minutes"] * 60 + d["clock_seconds"]
    period = d["period_number"]
    d["elapsed"] = np.where(period <= 2, period * HALF, 2 * HALF + (period - 2) * OVERTIME) - clock
    d["total"] = d["home_score"].fillna(0) + d["away_score"].fillna(0)
    # Same-second plays: the running total is the order they were scored in.
    d = d.sort_values(["i", "period_number", "elapsed", "total", "sequence_number"], kind="stable")
    d["side"] = np.select([d["team_id"] == d["home_id"], d["team_id"] == d["away_id"]], [0, 1], -1)
    d[["home_score", "away_score", "score_value"]] = d[["home_score", "away_score", "score_value"]].fillna(0).astype(int)

    rows = [None] * len(finals)
    for i, g in d.groupby("i", sort=False):
        s = g[g["scored"]]
        events = _events_from_plays(s["elapsed"].tolist(), s["side"].tolist(), s["score_value"].tolist())
        if not _adds_up(events, finals[i]):
            events = _events_from_score(g["elapsed"].tolist(), g["home_score"].tolist(), g["away_score"].tolist())
            if not _adds_up(events, finals[i]):
                continue
        last_period = int(g["period_number"].max())
        length = 2 * HALF + max(last_period - 2, 0) * OVERTIME
        if not _has_hole(events, length):
            rows[i] = summarize(events, length)
    return rows


def write_runs(season_dir, team_games, pbp):
    """team_games: write_team_games' result (or team-games.json, loaded)."""
    if not team_games:
        return None
    rows = game_rows(team_games, pbp)
    with open(os.path.join(season_dir, "splits", "runs.json"), "w") as handle:
        handle.write(json.dumps({"run_min": RUN_MIN, "games": rows}, separators=(",", ":"), allow_nan=False))
    print(f"  splits/runs.json  — {sum(r is not None for r in rows):,} of {len(rows):,} games")
    return rows
