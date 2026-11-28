"""site/data/search.json — the site-wide search box's index (site/js/search.js).

Every player with a career table (so his player page works) and every D-I team,
across all built seasons, in compact rows the browser filters as you type:

    players  [id, name, pos, team_id, season, first_season, minutes]
             team/season = his latest season; minutes = career total (ranks
             regulars above walk-ons with the same name)
    teams    [id, name, short, abbr, conf, season]   latest season the team is D-I
    seasons  built seasons, newest first (seasons.json order)

Names come from each season's games/teams/{id}.json roster (every player who
appeared, not just the Player Stats table); seasons and teams from careers/.
Games aren't indexed: a two-team search reads each season's games/index.json.
"""
import json
import os
import re

from hoglib.io import sanitize_for_json


def _load(path, default=None):
    if not os.path.exists(path):
        return default
    with open(path) as handle:
        return json.load(handle)


def write_search_index(data_dir):
    seasons = _load(os.path.join(data_dir, "seasons.json"), [])
    built = sorted(int(d) for d in os.listdir(data_dir) if re.fullmatch(r"\d{4}", d))

    # Names/positions from game-file rosters, oldest → newest so the latest wins.
    names = {}
    short = {}
    for season in built:
        teams_dir = os.path.join(data_dir, str(season), "games", "teams")
        if os.path.isdir(teams_dir):
            for filename in os.listdir(teams_dir):
                roster = (_load(os.path.join(teams_dir, filename), {}) or {}).get("roster", {})
                for pid, (name, pos, *_) in roster.items():
                    if name:
                        names[int(pid)] = (name, pos)
        index = _load(os.path.join(data_dir, str(season), "games", "index.json"), {}) or {}
        for tid, row in (index.get("teams") or {}).items():
            short[int(tid)] = row[1] if len(row) > 1 else row[0]

    # Abbreviations exist only for the live season's upcoming file.
    abbr = {}
    if seasons:
        upcoming = _load(os.path.join(data_dir, str(seasons[0]), "games", "upcoming.json"), {}) or {}
        for tid, row in (upcoming.get("teams") or {}).items():
            if len(row) > 2 and row[2]:
                abbr[int(tid)] = row[2]
            short.setdefault(int(tid), row[1] if len(row) > 1 else row[0])

    # D-I teams: every season's Team Stats table; the latest season wins.
    teams = {}
    for season in built:
        stats = _load(os.path.join(data_dir, str(season), "team-stats-all.json"), {}) or {}
        for t in stats.get("team_stats", []):
            if t.get("conf"):
                teams[int(t["team_id"])] = [int(t["team_id"]), t["team"], short.get(int(t["team_id"]), t["team"]),
                                            abbr.get(int(t["team_id"])), t["conf"], season]

    players = []
    careers_dir = os.path.join(data_dir, "careers")
    for filename in os.listdir(careers_dir) if os.path.isdir(careers_dir) else []:
        for pid, rows in (_load(os.path.join(careers_dir, filename), {}) or {}).items():
            pid = int(pid)
            if pid not in names or not rows:
                continue
            latest = max(rows, key=lambda r: r["s"])
            minutes = sum((r.get("gp") or 0) * (r.get("mpg") or 0) for r in rows)
            name, pos = names[pid]
            players.append([pid, name, pos, latest.get("tid"), latest["s"],
                            min(r["s"] for r in rows), int(round(minutes))])
    players.sort(key=lambda p: -p[6])

    out = {"seasons": seasons, "players": players, "teams": sorted(teams.values(), key=lambda t: t[1])}
    with open(os.path.join(data_dir, "search.json"), "w") as handle:
        handle.write(json.dumps(sanitize_for_json(out), separators=(",", ":"), allow_nan=False))
    size = os.path.getsize(os.path.join(data_dir, "search.json"))
    print(f"  search.json  {len(players):,} players, {len(teams):,} teams  ({size / 1e6:.1f} MB)")
