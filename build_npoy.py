"""
build_npoy.py — National Player of the Year leaderboard, from this season's stats only.

The model (fit to the 2002–2026 winners; see npoy_history.py / npoy_candidates.py /
npoy_games.py for the data):

    box   = PTS + REB + AST + STL + BLK + EFF          (per game, every weight 1)
            EFF = points above what a D-I-average shooter scores on the same
                  attempts: PTS − 2 × D-I TS% × (FGA + 0.44 FTA)
    score = box × win% ^ WIN_PCT_EXP × exp(RATING_EXP × rating / 10)
            rating = the team's schedule-adjusted scoring margin (points per game vs an
                     average D-I team, home court removed), solved from this season's
                     regular-season scores
    prob  = softmax(SHARPNESS × score) over the top POOL scores — the chance each
            player wins if the season ended today

Out of sample (leave one season out) the winner ranked #1 in 15 of 25 seasons and in
the top 3 in 22; equal box weights beat every fitted set of weights.

Inputs: the ingest schedule (scores, home/away, neutral sites) and
site/data/{SEASON}/player-stats.json (regular season), so it runs after build_site.py.

Output: site/data/{SEASON}/npoy.json — every qualified player (the NPOY tab on the
Player Stats page merges it into each row by id)

Run:  python build_npoy.py          OVERRIDE_SEASON=2026 python build_npoy.py
"""
import json
import os
from datetime import date

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import lsqr

from hoglib import feeds
from hoglib.io import sanitize_for_json
from hoglib.season import detect_season

SEASON = detect_season()
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
SEASON_DIR = os.path.join(PROJECT_ROOT, "site", "data", str(SEASON))

# ── Model settings (fit to 2002–2026; adjust here) ──────────────────────────
BOX_WEIGHTS = {"pts": 1.0, "reb": 1.0, "ast": 1.0, "stl": 1.0, "blk": 1.0, "eff": 1.0}
WIN_PCT_EXP = 0.425      # team multiplier: win% ^ this
RATING_EXP = 0.146       # team multiplier: exp(this × rating / 10)
SHARPNESS = 0.451        # how far ahead a score has to be to dominate the probabilities
POOL = 80                # probabilities are shared among the top this-many scores
MIN_GAME_SHARE = 0.6     # a player must have played this share of his team's games

RIDGE = 1.0              # rating solve: light damping
NON_DI_MAX_GAMES = 8     # teams with fewer games in the feed are non-D-I opponents, pooled


def team_ratings(games):
    """Schedule-adjusted margin per team: margin = r_home − r_away + home court (not at
    neutral sites). Non-D-I opponents are pooled into one team. Same solve as the fit."""
    g = games.copy()
    counts = pd.concat([g.home_id, g.away_id]).value_counts()
    cutoff = min(NON_DI_MAX_GAMES, 0.4 * counts.median())       # early season: fewer games for everyone
    small = set(counts[counts < cutoff].index)
    for col in ("home_id", "away_id"):
        g.loc[g[col].isin(small), col] = -1
    ids = sorted(set(g.home_id) | set(g.away_id))
    ix = {t: i for i, t in enumerate(ids)}
    k, m = len(ids), len(g)
    r = np.arange(m)
    A = csr_matrix((np.r_[np.ones(m), -np.ones(m), (~g.neutral).astype(float)],
                    (np.r_[r, r, r], np.r_[g.home_id.map(ix), g.away_id.map(ix), np.full(m, k)])),
                   shape=(m, k + 1))
    sol = lsqr(A, (g.home_pts - g.away_pts).to_numpy(float), damp=RIDGE ** 0.5)[0]
    rating = pd.Series(sol[:k], index=ids)
    rating -= rating.drop(-1, errors="ignore").mean()
    return rating.drop(-1, errors="ignore"), sol[k]


def season_games():
    s = feeds.load_schedule(SEASON)
    s = s[(s["season_type"] == 2) & s["status_type_completed"].fillna(False).astype(bool)]
    s = s.dropna(subset=["home_id", "away_id", "home_score", "away_score"])
    return pd.DataFrame({
        "home_id": s["home_id"].astype(int), "away_id": s["away_id"].astype(int),
        "home_pts": s["home_score"].astype(int), "away_pts": s["away_score"].astype(int),
        "neutral": s["neutral_site"].fillna(False).astype(bool),
    }).reset_index(drop=True)


def records(games):
    home_win = games.home_pts > games.away_pts
    wins = pd.concat([games.home_id[home_win], games.away_id[~home_win]]).value_counts()
    played = pd.concat([games.home_id, games.away_id]).value_counts()
    out = pd.DataFrame({"games": played}).assign(wins=wins).fillna(0).astype(int)
    out["losses"] = out.games - out.wins
    return out


def main():
    games = season_games()
    rating, home_court = team_ratings(games)
    rec = records(games)

    with open(os.path.join(SEASON_DIR, "player-stats.json")) as fh:
        p = pd.DataFrame(json.load(fh)["players"])
    tsa = p.fgapg + 0.44 * p.ftapg
    d1_ts = (p.ppg * p.gp).sum() / (2 * (tsa * p.gp).sum())

    p = p.assign(rating=p.tid.map(rating), wins=p.tid.map(rec.wins), losses=p.tid.map(rec.losses),
                 team_games=p.tid.map(rec.games))
    p = p.dropna(subset=["rating", "team_games"])
    p = p[p.gp >= MIN_GAME_SHARE * p.team_games].copy()
    p["eff"] = p.ppg - 2 * d1_ts * (p.fgapg + 0.44 * p.ftapg)
    p["box"] = sum(w * p[col] for col, w in
                   {"ppg": BOX_WEIGHTS["pts"], "rpg": BOX_WEIGHTS["reb"], "apg": BOX_WEIGHTS["ast"],
                    "spg": BOX_WEIGHTS["stl"], "bpg": BOX_WEIGHTS["blk"], "eff": BOX_WEIGHTS["eff"]}.items())
    p["win_pct"] = p.wins / p.team_games
    p["team_mult"] = p.win_pct ** WIN_PCT_EXP * np.exp(RATING_EXP * p.rating / 10)
    p["score"] = p.box * p.team_mult
    p = p.sort_values("score", ascending=False).reset_index(drop=True)
    z = SHARPNESS * p.score.head(POOL)
    p["prob"] = (np.exp(z - z.max()) / np.exp(z - z.max()).sum()).reindex(p.index).fillna(0.0)

    # Compact: one array per player in COLS order. Names/teams come from the
    # player-stats rows the page already has; the box stats here are the
    # regular-season ones the score was built from.
    cols = ["id", "rk", "w", "l", "rtg", "wpct", "ppg", "rpg", "apg", "spg", "bpg", "ts",
            "eff", "box", "mult", "score", "prob"]
    rows = [[int(r.id), i + 1, int(r.wins), int(r.losses), round(r.rating, 1), round(r.win_pct, 3),
             r.ppg, r.rpg, r.apg, r.spg, r.bpg, r.ts, round(r.eff, 1), round(r.box, 1),
             round(r.team_mult, 3), round(r.score, 1), float(f"{r.prob:.3g}")]   # sig figs: #7 can be 0.00004
            for i, r in enumerate(p.itertuples())]

    out = {"meta": {"season": SEASON, "built_at": date.today().isoformat(), "games": len(games),
                    "d1_ts": round(d1_ts, 4), "home_court": round(home_court, 2),
                    "model": {"box_weights": BOX_WEIGHTS, "win_pct_exp": WIN_PCT_EXP,
                              "rating_exp": RATING_EXP, "sharpness": SHARPNESS, "pool": POOL}},
           "cols": cols, "rows": rows}
    path = os.path.join(SEASON_DIR, "npoy.json")
    with open(path, "w") as fh:
        json.dump(sanitize_for_json(out), fh, allow_nan=False, separators=(",", ":"))
    print(f"  npoy.json  {len(rows)} players from {len(games):,} games  "
          f"(#1 {p.n.iloc[0]}, {p.prob.iloc[0]:.0%})")


if __name__ == "__main__":
    main()
