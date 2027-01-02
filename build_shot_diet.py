"""
build_shot_diet.py — per-player "shot diet" tables (rim / mid-range / three).

A player's shot diet is his field-goal attempts split three ways, by the KIND of
shot the play-by-play says it was:

    rim   — layups, dunks and tip-ins
    three — three-point attempts
    mid   — every other two-point attempt (floaters and hooks out to long twos)

The three shares sum to 100%. Shot type, not location, because it is recorded for
every season (ESPN's shot coordinates cover only 10-27% of 2021-25 shots) and is
steadier from arena to arena than where the scorer taps the floor. So Rim% will
not equal the share of shots in the shot chart's rim zone, which goes by distance.

rim_fg_pct and mid_fg_pct are his FG% (0-1) on those same attempts, blank below
MIN_FG_PCT_ATTEMPTS of them.

The average distances further down DO come from the coordinates, sorted into twos
and threes by the same arc as the shot charts (hoglib.zones). They exist only
where shots_{SEASON}.parquet does — build_shots_data.py writes it for the current
season — and are blank for past seasons, whose shares come straight from the
play-by-play.

Scopes mirror the player-stats scope masks (game-id sets from the schedule):
    shot_diet_{SEASON}.csv          — regular season   (season_type 2, no conf tourney)
    shot_diet_{SEASON}_all.csv      — regular + postseason
    shot_diet_{SEASON}_post.csv     — postseason        (season_type 3 + conf tourneys)
    shot_diet_{SEASON}_conf.csv     — conference        (regular league games)
    shot_diet_{SEASON}_nonconf.csv  — non-conference    (regular games, not league)
    each: athlete_id, team_id, fga, rim_rate, mid_rate, three_rate,
          rim_fg_pct, mid_fg_pct, avg_2pa_dist, avg_3pa_dist

Also the average distance (feet, from the center of the hoop) of the player's
two- and three-point attempts. ESPN places shots on a 1-ft grid, so these are good to ~0.5 ft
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
from hoglib.shot_types import field_goal_attempts, located_shots, shots_path, typed_shots

# Below this many tracked FGA in a scope, the diet is too small a sample to trust,
# so the rates are left blank (matches the rotation-player focus of the table).
MIN_TRACKED_FGA = 20
# Fewest two- (or three-) point attempts for an average distance of that kind.
MIN_DIST_ATTEMPTS = 10
# Fewest attempts at a spot for a FG% there.
MIN_FG_PCT_ATTEMPTS = 10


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


def _scope_table(typed, located, games):
    """One scope's per-(team, player) shot-diet table for a game-id set."""
    cols = ["athlete_id", "team_id", "fga", "rim_rate", "mid_rate", "three_rate",
            "rim_fg_pct", "mid_fg_pct",
            "avg_2pa_dist", "avg_3pa_dist"]
    if not games:
        return pd.DataFrame(columns=cols)

    s = typed[typed["game_id"].isin(games)]
    grouped = (s.groupby(["team_id", "athlete_id"])[["is_rim", "is_mid", "is_three"]]
                 .sum().reset_index())
    grouped["fga"] = grouped[["is_rim", "is_mid", "is_three"]].sum(axis=1)
    grouped = grouped[grouped["fga"] > 0].copy()

    enough = grouped["fga"] >= MIN_TRACKED_FGA
    for bucket, rate in (("is_rim", "rim_rate"), ("is_mid", "mid_rate"),
                         ("is_three", "three_rate")):
        grouped[rate] = np.where(
            enough, (100 * grouped[bucket] / grouped["fga"]).round(1), np.nan)

    # FG% on rim and mid attempts. (Threes already have one, from the box score.)
    for bucket, out in (("is_rim", "rim_fg_pct"), ("is_mid", "mid_fg_pct")):
        kind = s[s[bucket] == 1].groupby(["team_id", "athlete_id"])["made"].agg(["mean", "size"])
        kind[out] = kind["mean"].where(kind["size"] >= MIN_FG_PCT_ATTEMPTS).round(3)
        grouped = grouped.merge(kind[[out]].reset_index(), on=["team_id", "athlete_id"], how="left")

    # Average attempt distance by kind.
    s = located[located["game_id"].isin(games)]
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
    has_locations = os.path.exists(shots_path(PROJECT_ROOT, SEASON))
    shots = field_goal_attempts(PROJECT_ROOT, SEASON)
    typed = typed_shots(shots)
    located = located_shots(shots) if has_locations else located_shots(shots.iloc[:0])
    scopes = _game_scopes()
    print(f"  {len(typed):,} tracked FGA; scope game counts: "
          + ", ".join(f"{k or 'reg'}={len(v)}" for k, v in scopes.items()))
    for suffix, games in scopes.items():
        tbl = _scope_table(typed, located, games)
        path = os.path.join(PROJECT_ROOT, f"shot_diet_{SEASON}{suffix}.csv")
        tbl.to_csv(path, index=False)
        print(f"  {os.path.basename(path)} — {len(tbl)} players")
        if not has_locations:
            continue
        team = _team_table(located, games)
        path = os.path.join(PROJECT_ROOT, f"shot_diet_team_{SEASON}{suffix}.csv")
        team.to_csv(path, index=False)
        print(f"  {os.path.basename(path)} — {len(team)} teams")


if __name__ == "__main__":
    main()
