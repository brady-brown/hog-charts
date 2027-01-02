"""Field goal attempts by kind of shot (rim / mid / three), from the play-by-play.

One copy for build_shot_diet.py (Player Stats' Shooting Splits tab) and the
Custom scope's per-game file (hoglib/splits.py), so both count shots the same way.
Rim = layups, dunks and tip-ins; mid = every other two.
"""
import os

import numpy as np
import pandas as pd

RIM_SHOT_TYPES = ["LayUpShot", "DunkShot", "TipShot"]   # play-by-play type_text


def shots_path(root, season):
    return os.path.join(root, f"shots_{season}.parquet")


def field_goal_attempts(root, season):
    """Every FGA with a known shooter, from the shot file or the play-by-play."""
    columns = ["game_id", "team_id", "athlete_id_1", "home_team_id", "away_team_id",
               "coordinate_x", "coordinate_y", "type_text", "text", "scoring_play"]
    if os.path.exists(shots_path(root, season)):
        shots = pd.read_parquet(shots_path(root, season), columns=columns)
    else:
        from hoglib import feeds
        pbp = feeds.load_pbp(season)
        shots = pbp.loc[pbp["shooting_play"] == True, columns].copy()
    shots = shots.rename(columns={"athlete_id_1": "athlete_id"})
    # Free throws are shooting plays too, placed at the basket (0 ft). Drop them
    # exactly as build_site.py does before its shot charts.
    is_free_throw = (shots["type_text"].str.contains("Free", case=False, na=False)
                     | shots["text"].str.contains("free throw", case=False, na=False))
    shots = shots[~is_free_throw].copy()
    for col in ("game_id", "team_id", "athlete_id", "home_team_id", "away_team_id"):
        shots[col] = pd.to_numeric(shots[col], errors="coerce").astype("Int64")
    return shots.dropna(subset=["game_id", "team_id", "athlete_id"])


def typed_shots(shots):
    """Label each FGA rim / mid / three from its play-by-play type and text."""
    is_rim   = shots["type_text"].isin(RIM_SHOT_TYPES)
    is_three = ~is_rim & shots["text"].str.contains("three point", case=False, na=False)
    # A jumper with no description could be a two or a three, so leave it out.
    known = is_rim | shots["text"].notna()
    out = shots[["game_id", "team_id", "athlete_id"]].assign(
        is_rim=is_rim.astype(int), is_mid=(~is_rim & ~is_three).astype(int),
        is_three=is_three.astype(int), made=(shots["scoring_play"] == True).astype(int))
    return out[known]


def located_shots(shots):
    """FGA with a location: distance, and two or three by the shot chart's arc.

    Mirrors classify_shot_zones() in hoglib/zones.py; heaves are dropped.
    """
    from hoglib.zones import THREE_POINT_RADIUS as THREE, CORNER_X
    shots = shots.dropna(subset=["coordinate_x", "coordinate_y"])
    lateral  = -shots["coordinate_y"]
    toward   = 41.75 - shots["coordinate_x"].abs()
    distance = np.sqrt(lateral**2 + toward**2)
    is_three = (distance >= THREE) | (
        (lateral.abs() >= CORNER_X) & (toward <= np.sqrt(THREE**2 - CORNER_X**2)))
    shots = shots.assign(dist=distance, is_three=is_three.astype(int))
    return shots[distance < 40]


# Per player-game counts, in payload order (split-engine.js reads them by name):
# attempts and makes at the rim / mid / three, then assisted makes.
GAME_SHOT_STATS = ["rma", "rmm", "mda", "mdm", "tda", "tdm", "asm"]
# Located twos and threes: how many, and total distance in tenths of a foot.
GAME_DISTANCE_STATS = ["d2n", "d2s", "d3n", "d3s"]


def player_game_shots(shots, has_locations):
    """(stat names, {(game_id, athlete_id): [counts]}) for the Custom scope."""
    typed = typed_shots(shots)
    made = typed["made"]
    assisted = shots.loc[typed.index, "text"].str.contains("assist", case=False, na=False)
    counts = typed[["game_id", "athlete_id"]].assign(
        rma=typed["is_rim"], rmm=typed["is_rim"] * made,
        mda=typed["is_mid"], mdm=typed["is_mid"] * made,
        tda=typed["is_three"], tdm=typed["is_three"] * made,
        asm=assisted.astype(int) * made)
    names = list(GAME_SHOT_STATS)
    table = counts.groupby(["game_id", "athlete_id"])[names].sum()
    if has_locations:
        loc = located_shots(shots)
        three, tenths = loc["is_three"], loc["dist"] * 10
        dist = loc[["game_id", "athlete_id"]].assign(
            d2n=1 - three, d2s=tenths * (1 - three), d3n=three, d3s=tenths * three)
        table = table.join(dist.groupby(["game_id", "athlete_id"])[GAME_DISTANCE_STATS].sum(), how="left")
        names += GAME_DISTANCE_STATS
    table = table.fillna(0).round().astype(int)
    return names, {(int(g), int(a)): list(map(int, row)) for (g, a), row in
                   zip(table.index, table[names].to_numpy())}
