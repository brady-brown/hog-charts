"""Player plus-minus (+/-) from the Lineup Builder stints — current season only.

lineup_builder_stints_{season}.parquet (build_lineups.py) holds every stint of
every game: the team's five players on the floor and the points scored for (PF)
and against (PA) while they were. A player's +/- in a game is PF − PA summed
over the stints he played.

Play-by-play is sometimes missing stretches of a game, and then the stints
can't add up to the real final margin. A team-game counts only when its stints
reproduce the final margin within MARGIN_TOLERANCE points (≈93% of team-games);
the rest are left out of the +/- entirely — total and games alike — so a broken
feed can't distort either number.

    player_games(stints_path, team_box) → DataFrame game_id, team_id, athlete_id, pm
    scope_totals(per_game, game_ids)    → DataFrame athlete_id, team_id, plus_minus, pm_games
"""
import os

import pandas as pd

MARGIN_TOLERANCE = 2
_SLOTS = ["p1", "p2", "p3", "p4", "p5"]


def player_games(stints_path, team_box):
    if not stints_path or not os.path.exists(stints_path):
        return None
    stints = pd.read_parquet(stints_path, columns=["game_id", "team_id", *_SLOTS, "PF", "PA"])
    for col in ("game_id", "team_id"):
        stints[col] = pd.to_numeric(stints[col], errors="coerce")
    stints = stints.dropna(subset=["game_id", "team_id"])
    stints[["game_id", "team_id"]] = stints[["game_id", "team_id"]].astype(int)
    stints["pm"] = stints["PF"] - stints["PA"]

    # Which team-games' stints add up to the final margin.
    box = team_box[["game_id", "team_id", "team_score", "opponent_team_score"]].copy()
    for col in box.columns:
        box[col] = pd.to_numeric(box[col], errors="coerce")
    box = box.dropna().astype(int).drop_duplicates(["game_id", "team_id"])
    box["final"] = box["team_score"] - box["opponent_team_score"]
    sums = stints.groupby(["game_id", "team_id"], as_index=False)["pm"].sum()
    sums = sums.merge(box[["game_id", "team_id", "final"]], on=["game_id", "team_id"])
    good = sums.loc[(sums["pm"] - sums["final"]).abs() <= MARGIN_TOLERANCE, ["game_id", "team_id"]]

    long = stints.melt(id_vars=["game_id", "team_id", "pm"], value_vars=_SLOTS, value_name="athlete_id")
    long["athlete_id"] = pd.to_numeric(long["athlete_id"], errors="coerce")
    long = long.dropna(subset=["athlete_id"])
    long["athlete_id"] = long["athlete_id"].astype(int)
    per_game = long.groupby(["game_id", "team_id", "athlete_id"], as_index=False)["pm"].sum()
    per_game = per_game.merge(good, on=["game_id", "team_id"])
    per_game["pm"] = per_game["pm"].round().astype(int)
    return per_game


def scope_totals(per_game, game_ids):
    if per_game is None:
        return None
    sub = per_game[per_game["game_id"].isin(game_ids)]
    return (sub.groupby(["athlete_id", "team_id"])
               .agg(plus_minus=("pm", "sum"), pm_games=("pm", "size"))
               .reset_index())
