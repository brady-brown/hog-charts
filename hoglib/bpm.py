"""Box Plus-Minus (BPM 2.0) for college player-seasons, from box scores only.

Used by predictor.roster_production_features to value last season's returning,
incoming and departed players. It replaced RAPM there: ESPN has no substitution
data before January 2025, so most past-season RAPM came from broken lineups.

Coefficients: basketball-reference.com/about/bpm2.html. Position and offensive
role are estimated from the box score, as published. Each roster's BPM is then
shifted so it adds up to the team's opponent-adjusted Net rating, which is what
puts players from strong and weak schedules on one scale.
"""
import numpy as np
import pandas as pd

MIN_TEAM_GAMES = 15          # leaves out non-D-I opponents, which have only a few box scores
MIN_MINUTES = 100            # fewer than this: no BPM
CLIP = (-15, 20)

_COLUMNS = {"minutes": "minutes", "points": "pts", "field_goals_made": "fgm", "field_goals_attempted": "fga",
            "three_point_field_goals_made": "tpm", "free_throws_attempted": "fta", "offensive_rebounds": "orb",
            "defensive_rebounds": "drb", "assists": "ast", "steals": "stl", "blocks": "blk", "turnovers": "tov",
            "fouls": "pf"}
_RATES = [c for c in _COLUMNS.values() if c != "minutes"]
_POSITION = {"Center": 5, "Forward": 4, "Power Forward": 4, "Small Forward": 3, "Shooting Guard": 2,
             "Point Guard": 1, "Guard": 1.75}


def season_bpm(player_box, team_box, net_eff):
    """One season's BPM: DataFrame of team_id, athlete_id, minutes, bpm.

    player_box, team_box: that season's per-game box scores (numpy dtypes).
    net_eff: {team_id: opponent-adjusted Net rating}.
    """
    tb = team_box
    poss = (tb["field_goals_attempted"] + 0.44 * tb["free_throws_attempted"]
            - tb["offensive_rebounds"] + tb["turnovers"])
    teams = pd.DataFrame({"team_id": tb["team_id"], "poss": poss,
                          "margin": tb["team_score"] - tb["opponent_team_score"]})
    teams = teams.groupby("team_id").agg(poss=("poss", "sum"), margin=("margin", "mean"), n=("poss", "size"))
    teams["net"] = teams.index.map(net_eff)
    teams = teams[(teams["n"] >= MIN_TEAM_GAMES) & (teams["poss"] > 0)].dropna(subset=["net"])

    box = player_box[player_box["athlete_id"].notna() & player_box["team_id"].isin(teams.index)]
    B = box[["team_id", "athlete_id"]].astype("int64")
    for col, short in _COLUMNS.items():
        B[short] = pd.to_numeric(box[col], errors="coerce").fillna(0.0).astype(float)
    B["pos0"] = box["athlete_position_name"].map(_POSITION).astype(float)
    B = B.groupby(["team_id", "athlete_id"]).agg({**{c: "sum" for c in _COLUMNS.values()}, "pos0": "last"})
    B = B[B["minutes"] > 0].reset_index()

    # Per 100 possessions on the floor; share sums to 1 per team.
    B["share"] = B["minutes"] / B.groupby("team_id")["minutes"].transform("sum")
    on_floor = 5 * B["share"] * B["team_id"].map(teams["poss"])
    B[_RATES] = B[_RATES].mul(100 / on_floor, axis=0)

    team_avg = lambda s: (s * B["share"]).groupby(B["team_id"]).transform("sum")
    pct = lambda s: s / (5 * team_avg(s)).replace(0, np.nan)              # share of the team's stat
    shrink = lambda est, prior: (est * B["minutes"] + prior * 250) / (B["minutes"] + 250)

    def center(v):                                                       # shift until the team averages 3
        shift = 0
        for _ in range(25):
            shift = shift + 3 - team_avg((v + shift).clip(1, 5))
        return (v + shift).clip(1, 5)

    shots = B["fga"] + 0.44 * B["fta"]
    per_shot = B["pts"] / shots.replace(0, np.nan)
    team_per_shot = team_avg(B["pts"]) / team_avg(shots)
    adj_pts = ((per_shot - team_per_shot + 1.0) * shots).fillna(0)

    # Position 1 (point guard) to 5 (center); offensive role 1 (creator) to 5 (receiver).
    pos = center(shrink((2.130 + 8.668 * pct(B["orb"] + B["drb"]) - 2.486 * pct(B["stl"]) + 0.992 * pct(B["pf"])
                         - 3.536 * pct(B["ast"]) + 1.667 * pct(B["blk"])).fillna(3), B["pos0"].fillna(3)))
    threshold_pts = (per_shot - (team_per_shot - 0.33)).fillna(0) * shots
    role = center(shrink((6 - 6.642 * pct(B["ast"]) - 8.544 * pct(threshold_pts)).fillna(4), 4))

    at = lambda one, five, where: one + (five - one) * (where - 1) / 4
    raw = (0.860 * adj_pts + 0.389 * B["tpm"] + at(0.580, 1.034, pos) * B["ast"] - 0.964 * B["tov"]
           + at(0.613, 0.181, pos) * B["orb"] + at(0.116, 0.181, pos) * B["drb"]
           + at(1.369, 1.008, pos) * B["stl"] + at(1.327, 0.703, pos) * B["blk"] - 0.367 * B["pf"]
           + at(-0.560, -0.780, role) * B["fga"] + at(-0.246, -0.343, role) * B["fta"]
           + np.where(pos < 3, -0.818 * (3 - pos) / 2, 0) + 1.387 * (role - 3))

    # Team adjustment, with the published credit for easing off with a lead
    # (0.35 / 2 per point of average lead; average lead ~ 0.47 x final margin).
    net = B["team_id"].map(teams["net"]) + 0.175 * 0.47 * B["team_id"].map(teams["margin"])
    B["bpm"] = (raw + (net - 5 * team_avg(raw)) / 5).clip(*CLIP)
    return B.loc[B["minutes"] >= MIN_MINUTES, ["team_id", "athlete_id", "minutes", "bpm"]].reset_index(drop=True)
