"""
npoy_candidates.py — national player of the year candidate pool, 2002–2026,
with REGULAR-SEASON stats (conference tournaments included, NCAA/NIT excluded:
the award is voted on before the NCAA tournament).

Needs npoy_history.py's players.parquet (league leaderboard, 2004+; it includes
postseason games, so it's only used to choose who to look up) and polls.parquet
(final regular-season AP Top 25).

Per season, from ESPN's core API:
  - every AP Top 25 team's roster, so a player the leaderboard lost (it drops a
    record now and then) is still found;
  - regular-season stats for each Top 25 team's top 6 by PTS+REB+AST (leaderboard
    order), plus anyone on those rosters the leaderboard doesn't have (2002–03:
    every rostered player, since there's no leaderboard);
  - the same for the national top 30 by PTS+REB+AST (15+ games) on teams outside
    the Top 25 — the "special season" candidates (2004+ only);
  - each of those teams' regular-season record.

Writes raw_hogcharts/data/npoy/candidates.parquet (one row per player-season,
before the top-50 cut) and teams.parquet. Responses are cached like npoy_history.

Run:  python npoy_candidates.py [seasons...]
"""
import os
import re
import sys
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

from npoy_history import CORE, OUT, SEASONS, fetch

PER_TEAM = 6          # leaderboard players looked up per Top 25 team
NATIONAL = 30         # national PTS+REB+AST leaders outside the Top 25
NATIONAL_MIN_GP = 15
WORKERS = 4


def _id(ref, kind):
    return int(re.search(rf"/{kind}/(\d+)", ref).group(1))


def roster(season, team_id):
    d = fetch(f"{CORE}/seasons/{season}/teams/{team_id}/athletes?limit=200",
              f"roster_{season}_{team_id}.json")
    return [_id(it["$ref"], "athletes") for it in d.get("items", [])]


def _stat_row(season, athlete_id, stype):
    d = fetch(f"{CORE}/seasons/{season}/types/{stype}/athletes/{athlete_id}/statistics",
              f"stat_{season}_{athlete_id}.json" if stype == 2 else f"stat{stype}_{season}_{athlete_id}.json")
    row = {}
    for cat in d.get("splits", {}).get("categories", []):
        for st in cat.get("stats", []):
            row.setdefault(st["name"], st.get("value"))
    return row


RATES = {"fieldGoalPct": ("fieldGoalsMade", "fieldGoalsAttempted"),
         "threePointFieldGoalPct": ("threePointFieldGoalsMade", "threePointFieldGoalsAttempted"),
         "twoPointFieldGoalPct": ("twoPointFieldGoalsMade", "twoPointFieldGoalsAttempted"),
         "freeThrowPct": ("freeThrowsMade", "freeThrowsAttempted")}
RATIOS = {"assistTurnoverRatio": ("assists", "turnovers"), "stealFoulRatio": ("steals", "fouls"),
          "blockFoulRatio": ("blocks", "fouls"), "stealTurnoverRatio": ("steals", "turnovers")}


def _regular_from_split(full, post):
    """Regular season = all games (type 0) minus postseason (type 3). Counting stats
    subtract; averages, shooting percentages and ratios are recomputed; anything that
    can't be rebuilt from totals (PER, efficiency, plus/minus...) is left blank."""
    row = {}
    for k, v in full.items():
        if k.startswith("avg") or k in RATES or k in RATIOS:
            continue
        if isinstance(v, (int, float)) and k[0].islower() and not k.endswith(("Pct", "Efficiency", "Rating")) \
                and k not in ("pointsPerEstimatedPossessions", "plusMinus"):
            row[k] = v - (post.get(k) or 0)
        else:
            row[k] = None
    gp = row.get("gamesPlayed") or 0
    for k in full:
        if k.startswith("avg"):
            base = k[3].lower() + k[4:]
            row[k] = row[base] / gp if gp and row.get(base) is not None else None
    for k, (m, a) in RATES.items():
        row[k] = 100 * row[m] / row[a] if row.get(a) else None
    for k, (n, d) in RATIOS.items():
        row[k] = row[n] / row[d] if row.get(d) else None
    row["stats_rebuilt"] = True
    return row


def player_stats(season, athlete_id):
    """Regular-season stat line (types/2), or None if ESPN has none. Some seasons
    (2009) have no types/2 split, so it's rebuilt from all games minus postseason."""
    try:
        return _stat_row(season, athlete_id, 2) or None
    except Exception:
        pass
    try:
        full = _stat_row(season, athlete_id, 0)
    except Exception:
        return None
    try:
        post = _stat_row(season, athlete_id, 3)
    except Exception:
        post = {}
    return _regular_from_split(full, post) if full else None


def athlete_info(season, athlete_id):
    try:
        d = fetch(f"{CORE}/seasons/{season}/athletes/{athlete_id}", f"ath_{season}_{athlete_id}.json")
    except Exception:
        return {}
    return {"name": d.get("displayName"), "pos": (d.get("position") or {}).get("abbreviation"),
            "team_id": _id(d["team"]["$ref"], "teams") if d.get("team") else None}


def season_team(season, athlete_id):
    """The team a player actually played for that season, from his game log."""
    try:
        d = fetch(f"{CORE}/seasons/{season}/athletes/{athlete_id}/eventlog?limit=1",
                  f"elog_{season}_{athlete_id}.json")
    except Exception:
        return None
    teams = list((d.get("teams") or {}).keys())
    return int(teams[-1]) if teams else None


def team_info(season, team_id):
    out = {"season": season, "team_id": team_id}
    try:
        t = fetch(f"{CORE}/seasons/{season}/teams/{team_id}", f"team_{season}_{team_id}.json")
        out.update(team=t.get("displayName"), team_abbr=t.get("abbreviation"))
    except Exception:
        pass
    try:
        r = fetch(f"{CORE}/seasons/{season}/types/2/teams/{team_id}/record", f"rec_{season}_{team_id}.json")
        overall = next((i for i in r.get("items", []) if i.get("name") == "overall"), None)
        if overall:
            st = {s["name"]: s["value"] for s in overall.get("stats", [])}
            out.update(wins=st.get("wins"), losses=st.get("losses"), win_pct=st.get("winPercent"))
    except Exception:
        pass
    return out


def season_candidates(season, board, poll):
    top25 = set(poll["team_id"])
    board = board.copy()
    if len(board):
        board["pra"] = board["avgPoints"].fillna(0) + board["avgRebounds"].fillna(0) + board["avgAssists"].fillna(0)
    want = {}                                   # athlete_id -> {source, team_id}

    # The leaderboard tags every past season with a player's LATEST team (Omier's 2022
    # Arkansas State season shows as Baylor), so it's used only for its numbers. Teams
    # come from that season's rosters (Top 25) or the player's season game log (national).
    pra = (board.sort_values("gamesPlayed", ascending=False).drop_duplicates("athlete_id")
                .set_index("athlete_id")["pra"] if len(board) else pd.Series(dtype=float))
    on_top25 = set()
    for team_id in sorted(top25):
        ids = roster(season, team_id)
        on_top25.update(ids)
        listed = sorted((a for a in ids if a in pra.index), key=lambda a: -pra[a])
        for aid in listed[:PER_TEAM]:
            want.setdefault(aid, {"source": "top25", "team_id": team_id})
        for aid in ids:            # 2002–03 have no leaderboard: this takes everyone
            if aid not in pra.index:
                want.setdefault(aid, {"source": "top25_roster", "team_id": team_id})

    if len(board):
        outside = board[~board["athlete_id"].isin(on_top25) & (board["gamesPlayed"] >= NATIONAL_MIN_GP)]
        found = 0
        outside = outside.sort_values("pra", ascending=False).drop_duplicates("athlete_id")
        for aid, board_team in zip(outside["athlete_id"], outside["team_id"]):
            # game log first; older seasons often have an empty one, so fall back to the
            # season athlete record, then the leaderboard (both can be a later team)
            team_id = (season_team(season, int(aid)) or athlete_info(season, int(aid)).get("team_id")
                       or (int(board_team) if pd.notna(board_team) else None))
            if team_id is None or team_id in top25:
                continue
            want.setdefault(int(aid), {"source": "national", "team_id": team_id})
            found += 1
            if found == NATIONAL:
                break

    names = (board.drop_duplicates("athlete_id").set_index("athlete_id")[["name", "pos"]].to_dict("index")
             if len(board) else {})

    def one(item):
        aid, meta = item
        stats = player_stats(season, aid)
        if stats is None:
            return None
        info = names.get(aid) or athlete_info(season, aid)
        return {"season": season, "athlete_id": aid, "name": info.get("name"), "pos": info.get("pos"),
                "team_id": meta["team_id"], "source": meta["source"], **stats}

    with ThreadPoolExecutor(WORKERS) as pool:
        rows = [r for r in pool.map(one, want.items()) if r]
    cand = pd.DataFrame(rows)
    teams = sorted(set(cand["team_id"].dropna().astype(int))) if len(cand) else []
    with ThreadPoolExecutor(WORKERS) as pool:
        team_rows = list(pool.map(lambda t: team_info(season, t), teams))
    return cand, pd.DataFrame(team_rows)


def main():
    seasons = [int(a) for a in sys.argv[1:]] or list(SEASONS)
    players = pd.read_parquet(os.path.join(OUT, "players.parquet"))
    polls = pd.read_parquet(os.path.join(OUT, "polls.parquet"))
    failed = []
    for season in seasons:
        board = players[players["season"] == season]
        poll = polls[polls["season"] == season]
        try:
            c, t = season_candidates(season, board, poll)
        except Exception as exc:              # one bad season shouldn't sink the rest
            print(f"  {season}: FAILED — {type(exc).__name__}: {exc}", flush=True)
            failed.append(season)
            continue
        print(f"  {season}: {len(c)} players with stats from {c['team_id'].nunique() if len(c) else 0} teams "
              f"({c['source'].value_counts().to_dict() if len(c) else {}})", flush=True)
        for name, new in (("candidates", c), ("teams", t)):   # saved per season
            path = os.path.join(OUT, f"{name}.parquet")
            if os.path.exists(path):
                old = pd.read_parquet(path)
                new = pd.concat([old[old["season"] != season], new], ignore_index=True)
            new.sort_values("season").to_parquet(path, index=False)
    if failed:
        print(f"  failed seasons: {failed}")
    print(f"Wrote {OUT}/candidates.parquet and teams.parquet")


if __name__ == "__main__":
    main()
