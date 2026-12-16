"""Lineup Builder payloads: site/data/{season}/builder/{slug}.json.

Lineup Stats (build_site.py section 4) ships ANSWERS: the combos build_lineups
precomputed above a possession threshold. This ships EVIDENCE instead — every
lineup a team played and every shot taken while it was out there — so
lineup-builder.html can answer combinations nobody precomputed ("these three
on, that one off") with no threshold at all.

One payload per team covers every scope: each row carries a scope bitfield
(reg 1 / post 2 / conf 4 / nonconf 8) and the game it came from, so the
browser can mask by scope or by any custom slice of games (dates, last N,
venue, quadrant). Current season only — the page needs shot coordinates,
which ESPN only supplies densely for the live season.

Stints that share the same five in the same game are summed into ONE row
before shipping. Every query selects whole stints by who was on the floor (and
which game), so merging them changes no total.

Encoding (keep in step with site/js/lineup-engine.js):
    games   ESPN game ids this team played, as strings
    stride  ints per stints row (17)
    poss_scale  possessions are stored ×poss_scale (100) as ints, because
            0.44·FTA makes them fractional; one row per five per game means
            many rows, so ×10 rounding drifted visibly once summed
    stints  [p0..p4, PF, Poss_Off×scale, PA, Poss_Def×scale, seconds,
             scope_bits, game, AST, TOV, REB, STL, BLK]
            pN index into `roster`; game indexes `games`. The box counts are our
            team's, for the Lineup Stats custom scope's per-100 columns.
    shots   2 ints per shot — [row_index, code]
            code = zone_index×4 + made×2 + is_our_shot
"""

import json
import os

import numpy as np

from hoglib.io import sanitize_for_json, slugify

POSS_SCALE = 100
UNIT_KEY = ["team_id", "game_id", "p1", "p2", "p3", "p4", "p5", "scope"]
SUM_COLS = ["PF", "PA", "Poss_Off", "Poss_Def", "Seconds"]
BOX_COLS = ["AST", "TOV", "REB", "STL", "BLK"]


def write_builder(season_dir, stints_df, shots_df, box_df):
    """Write builder/{slug}.json for every team. Returns ({team name: slug}, bytes written)."""
    # Identity comes from the box score, the same source the shot pages use, so
    # a team's builder slug matches its shots/{slug}.json slug.
    player_names = (box_df.drop_duplicates("athlete_id")
                    .set_index("athlete_id")["athlete_display_name"].to_dict())
    team_names = (box_df[["team_id", "team_display_name"]].drop_duplicates()
                  .set_index("team_id")["team_display_name"].to_dict())

    # --- collapse stints into one row per (team, game, five, scope) ----------
    box_cols = [c for c in BOX_COLS if c in stints_df.columns]   # older parquets lack them
    box_cols = box_cols if len(box_cols) == len(BOX_COLS) else []
    stride = 12 + len(box_cols)
    units = (stints_df.groupby(UNIT_KEY, as_index=False)[SUM_COLS + box_cols].sum()
             .sort_values(UNIT_KEY))
    # Index of each row inside its team's payload — what the shot array points at.
    units["payload_index"] = units.groupby("team_id").cumcount()
    stint_index = stints_df.merge(
        units[UNIT_KEY + ["payload_index"]], on=UNIT_KEY, how="left"
    )[["game_id", "stint_id", "team_id", "payload_index"]]

    # Attach every shot to BOTH teams on the floor for that stint: our own shots
    # (is_our_shot=1) and the opponent's (0, i.e. our defense was out there).
    shot_rows = shots_df.merge(stint_index, on=["game_id", "stint_id"], how="inner",
                               suffixes=("_shooter", ""))
    shot_rows["code"] = (shot_rows["zone_index"].astype("int64") * 4
                         + shot_rows["made"].astype("int64") * 2
                         + (shot_rows["team_id_shooter"] == shot_rows["team_id"]).astype("int64"))
    shot_rows = shot_rows.sort_values(["team_id", "payload_index"])
    shots_by_team = dict(tuple(shot_rows.groupby("team_id")))

    out_dir = os.path.join(season_dir, "builder")
    os.makedirs(out_dir, exist_ok=True)
    slug_map, total_bytes = {}, 0

    for team_id, team_units in units.groupby("team_id"):
        name = team_names.get(team_id)
        if not name:
            continue
        roster_index, game_index, values = {}, {}, []
        for row in team_units.itertuples(index=False):
            for athlete_id in (row.p1, row.p2, row.p3, row.p4, row.p5):
                if athlete_id not in roster_index:
                    roster_index[athlete_id] = len(roster_index)
                values.append(roster_index[athlete_id])
            game = str(row.game_id)
            if game not in game_index:
                game_index[game] = len(game_index)
            values += [int(round(row.PF)), int(round(row.Poss_Off * POSS_SCALE)),
                       int(round(row.PA)), int(round(row.Poss_Def * POSS_SCALE)),
                       int(round(row.Seconds)), int(row.scope), game_index[game]]
            values += [int(round(getattr(row, c))) for c in box_cols]

        team_shots = shots_by_team.get(team_id)
        shot_values = []
        if team_shots is not None and len(team_shots):
            interleaved = np.empty(len(team_shots) * 2, dtype="int64")
            interleaved[0::2] = team_shots["payload_index"].to_numpy()
            interleaved[1::2] = team_shots["code"].to_numpy()
            shot_values = interleaved.tolist()

        slug = slugify(name)
        slug_map[name] = slug
        payload = {
            "team": name,
            "team_id": int(team_id),
            "roster": [{"id": int(pid), "n": str(player_names.get(pid, pid))} for pid in roster_index],
            "games": list(game_index),
            "stride": stride,
            "poss_scale": POSS_SCALE,
            "stints": values,
            "shots": shot_values,
        }
        path = os.path.join(out_dir, f"{slug}.json")
        with open(path, "w") as handle:
            handle.write(json.dumps(sanitize_for_json(payload), separators=(",", ":")))
        total_bytes += os.path.getsize(path)
    return slug_map, total_bytes
