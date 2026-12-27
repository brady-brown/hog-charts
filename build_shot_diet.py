"""
build_shot_diet.py — per-player "shot diet" tables (rim / mid-range / three).

A player's shot diet is WHERE he shoots from, as a share of his field-goal
attempts, collapsed into three intuitive buckets:

    rim   — Restricted Area (inside ~4 ft of the basket): layups, dunks, putbacks
    mid   — every other two-point attempt (short floaters out to long twos)
    three — three-point attempts

The three rates are computed from the SAME play-by-play shot coordinates, so for
a player with tracked shots they sum to 100% (heaves and coordinate-less shots
are dropped from the denominator).  This is deliberately coarser than the 14-zone
shot chart — it answers "does he live at the rim or settle for jumpers?" at a
glance, and drops straight into the player-stats table.

Coordinate → bucket boundaries MUST stay identical to classify_shot_zones() in
build_site.py (and classifyZone() in site/js/zone-chart.js) so the diet lines up
with the shot charts: RA < 4 ft, three at/beyond the 22.146 ft arc (or the corner
strip), everything else is mid.

SHOT DATA IS CURRENT-SEASON ONLY.  build_shots_data.py only writes
shots_{SEASON}.parquet for the current season (ESPN's historical shot
coordinates are unreliable — see the shot-chart pages), so past seasons get no
diet file and the columns come back blank in build_site.py, exactly like the
shot charts themselves.

Scopes mirror the player-stats scope masks (game-id sets from the schedule):
    shot_diet_{SEASON}.csv          — regular season   (season_type 2, no conf tourney)
    shot_diet_{SEASON}_all.csv      — regular + postseason
    shot_diet_{SEASON}_post.csv     — postseason        (season_type 3 + conf tourneys)
    shot_diet_{SEASON}_conf.csv     — conference        (regular league games)
    shot_diet_{SEASON}_nonconf.csv  — non-conference    (regular games, not league)
    each: athlete_id, team_id, fga, rim_rate, mid_rate, three_rate,
          avg_2pa_dist, avg_3pa_dist

Also the average distance (feet, from the center of the hoop) of the player's
two- and three-point attempts — the same distance that sorts shots into the
buckets above. ESPN places shots on a 1-ft grid, so these are good to ~0.5 ft
on a season's worth of attempts. Blank below MIN_DIST_ATTEMPTS of that kind.

Team tables, same scopes (shot_diet_team_{SEASON}{suffix}.csv, Team Stats):
    team_id, avg_2pa_dist, avg_3pa_dist          the team's own attempts
             opp_avg_2pa_dist, opp_avg_3pa_dist  attempts its opponents took against it

Run:  python build_shot_diet.py            (current season)
      OVERRIDE_SEASON=2025 python build_shot_diet.py
"""

import os
from datetime import date as _date

import numpy as np
import pandas as pd

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))

from hoglib.season import detect_season
SEASON = detect_season()

# Below this many tracked FGA in a scope, the diet is too small a sample to trust,
# so the rates are left blank (matches the rotation-player focus of the table).
MIN_TRACKED_FGA = 20
# Fewest two- (or three-) point attempts for an average distance of that kind.
MIN_DIST_ATTEMPTS = 10


def _game_scopes():
    """Game-id sets per scope, mirroring build_player_stats.py's scope masks.

    reg     = season_type 2 games that are NOT conference tournaments
    conf    = reg games flagged conference_competition (league games)
    nonconf = reg games that are NOT conference league games
    post    = season_type 3 (NCAA/NIT/…) plus the conference tournaments
    all     = reg ∪ post

    Conference tournaments are ESPN-tagged season_type 2 but belong to the
    postseason, so they are pulled out of reg/conf/nonconf and folded into post.
    """
    from hoglib.scopes import game_id_sets
    from hoglib import feeds
    s = game_id_sets(feeds.load_schedule(SEASON))
    return {"": s.reg, "_all": s.all, "_post": s.post,
            "_conf": s.conf, "_nonconf": s.nonconf}


def _classified_shots():
    """Load the shot parquet and label each FGA rim / mid / three.

    Mirrors classify_shot_zones() in build_site.py but collapses the 14 zones to
    three buckets. Returns rows with game_id, team_id, athlete_id and one of the
    bucket columns set; heaves and coordinate-less shots are dropped.
    """
    shots_path = os.path.join(PROJECT_ROOT, f"shots_{SEASON}.parquet")
    if not os.path.exists(shots_path):
        print(f"  [warn] {shots_path} not found — no shot-diet tables written")
        return None

    shots = pd.read_parquet(
        shots_path, columns=["game_id", "team_id", "athlete_id_1", "home_team_id", "away_team_id",
                             "coordinate_x", "coordinate_y", "type_text", "text"])
    shots = shots.rename(columns={"athlete_id_1": "athlete_id"})
    # The shot file holds free throws too, placed at the basket (0 ft). Drop them
    # exactly as build_site.py does before its shot charts — counted, they read
    # as rim attempts and pull every two-point distance toward 0.
    is_free_throw = (shots["type_text"].str.contains("Free", case=False, na=False)
                     | shots["text"].str.contains("free throw", case=False, na=False))
    shots = shots[~is_free_throw].drop(columns=["type_text", "text"])
    for col in ("game_id", "team_id", "athlete_id", "home_team_id", "away_team_id"):
        shots[col] = pd.to_numeric(shots[col], errors="coerce").astype("Int64")
    shots = shots.dropna(subset=["game_id", "team_id", "athlete_id",
                                 "coordinate_x", "coordinate_y"]).copy()

    # Boundary constants shared with the 14-zone classifier (hoglib.zones), so
    # the coarse rim/mid/three split lines up with the shot chart.
    from hoglib.zones import RESTRICTED_RADIUS as RA, THREE_POINT_RADIUS as THREE, CORNER_X
    Y_MEET = np.sqrt(THREE**2 - CORNER_X**2)

    lateral  = -shots["coordinate_y"]
    toward   = 41.75 - shots["coordinate_x"].abs()
    distance = np.sqrt(lateral**2 + toward**2)

    is_heave = distance >= 40
    is_rim   = ~is_heave & (distance < RA)
    is_three = ~is_heave & ~is_rim & (
        (distance >= THREE) | ((lateral.abs() >= CORNER_X) & (toward <= Y_MEET)))
    is_mid   = ~is_heave & ~is_rim & ~is_three

    shots = shots[~is_heave].copy()
    shots["is_rim"]   = is_rim[~is_heave].astype(int)
    shots["is_mid"]   = is_mid[~is_heave].astype(int)
    shots["is_three"] = is_three[~is_heave].astype(int)
    shots["dist"]     = distance[~is_heave]
    return shots


def _scope_table(shots, games):
    """One scope's per-(team, player) shot-diet table for a game-id set."""
    cols = ["athlete_id", "team_id", "fga", "rim_rate", "mid_rate", "three_rate",
            "avg_2pa_dist", "avg_3pa_dist"]
    if not games:
        return pd.DataFrame(columns=cols)

    s = shots[shots["game_id"].isin(games)]
    grouped = (s.groupby(["team_id", "athlete_id"])[["is_rim", "is_mid", "is_three"]]
                 .sum().reset_index())
    grouped["fga"] = grouped[["is_rim", "is_mid", "is_three"]].sum(axis=1)
    grouped = grouped[grouped["fga"] > 0].copy()

    enough = grouped["fga"] >= MIN_TRACKED_FGA
    for bucket, rate in (("is_rim", "rim_rate"), ("is_mid", "mid_rate"),
                         ("is_three", "three_rate")):
        grouped[rate] = np.where(
            enough, (100 * grouped[bucket] / grouped["fga"]).round(1), np.nan)

    # Average attempt distance by kind (two = rim + mid).
    s = s.assign(is_two=1 - s["is_three"])
    for flag, out in (("is_two", "avg_2pa_dist"), ("is_three", "avg_3pa_dist")):
        kind = s[s[flag] == 1].groupby(["team_id", "athlete_id"])["dist"].agg(["mean", "size"])
        kind[out] = kind["mean"].where(kind["size"] >= MIN_DIST_ATTEMPTS).round(1)
        grouped = grouped.merge(kind[[out]].reset_index(), on=["team_id", "athlete_id"], how="left")

    grouped["fga"] = grouped["fga"].astype(int)
    return (grouped[cols].sort_values("fga", ascending=False)
            .reset_index(drop=True))


def _team_table(shots, games):
    """One scope's per-team average 2PA / 3PA distance, taken and allowed."""
    cols = ["team_id", "avg_2pa_dist", "avg_3pa_dist", "opp_avg_2pa_dist", "opp_avg_3pa_dist"]
    if not games:
        return pd.DataFrame(columns=cols)
    s = shots[shots["game_id"].isin(games)].copy()
    # The defending team: the other side of the game.
    s["def_team_id"] = s["home_team_id"].where(s["team_id"] == s["away_team_id"], s["away_team_id"])
    out = None
    for side, prefix in (("team_id", ""), ("def_team_id", "opp_")):
        avg = (s.assign(kind=np.where(s["is_three"] == 1, f"{prefix}avg_3pa_dist", f"{prefix}avg_2pa_dist"))
                .pivot_table(index=side, columns="kind", values="dist", aggfunc="mean")
                .round(1).reset_index().rename(columns={side: "team_id"}))
        out = avg if out is None else out.merge(avg, on="team_id", how="outer")
    out = out.dropna(subset=["team_id"])
    out["team_id"] = out["team_id"].astype(int)
    return out.reindex(columns=cols)


def main():
    print(f"Building shot-diet tables for {SEASON} …")
    shots = _classified_shots()
    if shots is None:
        return
    scopes = _game_scopes()
    print(f"  {len(shots):,} tracked FGA; scope game counts: "
          + ", ".join(f"{k or 'reg'}={len(v)}" for k, v in scopes.items()))
    for suffix, games in scopes.items():
        tbl = _scope_table(shots, games)
        path = os.path.join(PROJECT_ROOT, f"shot_diet_{SEASON}{suffix}.csv")
        tbl.to_csv(path, index=False)
        print(f"  {os.path.basename(path)} — {len(tbl)} players")
        team = _team_table(shots, games)
        path = os.path.join(PROJECT_ROOT, f"shot_diet_team_{SEASON}{suffix}.csv")
        team.to_csv(path, index=False)
        print(f"  {os.path.basename(path)} — {len(team)} teams")


if __name__ == "__main__":
    main()
