"""NCAA NET rankings → site/data/{season}/net.json (live season only).

The NET is the NCAA's own ranking, and its quadrants (Quad 1–4) are what the
selection committee uses to grade wins. NCAA.com publishes it daily as a plain
HTML table (one row per D-I team, with each team's Quad 1–4 record), so the
nightly reads that page once and maps its school names to ESPN team ids.

Quadrants always use the opponent's *current* NET, so only today's table is
needed — a win can move between quadrants as the opponent's rank moves.

net.json:
    {"through": "2026-12-14", "fetched": "...", "ranks": {team_id: rank},
     "quads": {team_id: [[w, l] x 4]}}      # NCAA's own Quad 1–4 records

If the page can't be read, or still shows last season (the NET first appears in
early December), the previous net.json is left alone.
"""

import datetime as dt
import difflib
import html
import json
import os
import re
import unicodedata

import requests

NET_URL = "https://www.ncaa.com/rankings/basketball-men/d1/ncaa-mens-basketball-net-rankings"

# NCAA conference abbreviations → the conference names in team-stats JSON.
_CONF = {"CAA": "Coastal", "CUSA": "Conference USA", "Ivy League": "Ivy", "MAC": "Mid-American",
         "MVC": "Missouri Valley", "NEC": "Northeast", "OVC": "Ohio Valley", "Patriot": "Patriot League",
         "SoCon": "Southern", "UAC": "United Athletic", "WCC": "West Coast"}

# NCAA's abbreviations in school names ("Western Ky.", "Fla. Atlantic").
_ABBR = [("N.C.", "North Carolina"), ("Ky.", "Kentucky"), ("Mich.", "Michigan"), ("Fla.", "Florida"),
         ("Ark.", "Arkansas"), ("Caro.", "Carolina"), ("Ala.", "Alabama"), ("Ill.", "Illinois"),
         ("Ind.", "Indiana"), ("Tenn.", "Tennessee"), ("Ariz.", "Arizona"), ("Colo.", "Colorado"),
         ("Wash.", "Washington"), ("Conn.", "Connecticut"), ("Ga.", "Georgia"), ("La.", "Louisiana"),
         ("Mo.", "Missouri"), ("Val.", "Valley"), ("Col.", "College"), ("So.", "Southern"), ("U.", "")]

# Initialisms fuzzy matching can't resolve: NCAA name → ESPN short name (team_location).
_OVERRIDES = {"Southern California": "USC", "ETSU": "East Tennessee State", "CSUN": "Cal State Northridge",
              "LMU (CA)": "Loyola Marymount", "NIU": "Northern Illinois", "UNI": "Northern Iowa",
              "FIU": "Florida International", "UIW": "Incarnate Word", "UMES": "Maryland Eastern Shore"}


def _expand(name):
    for short, full in _ABBR:
        name = re.sub(r"(?<![A-Za-z])" + re.escape(short), full, name)
    return re.sub(r"\s*\([A-Z]{2}\)", "", name)        # "Miami (FL)" → "Miami"


def _norm(name):
    name = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode().lower()
    name = (name.replace("&", "and").replace("saint ", "st ").replace("st. ", "st ")
            .replace(" st.", " state").replace("state", "st").replace("university", ""))
    return re.sub(r"[^a-z0-9]", "", name)


def parse_table(page):
    """NET page HTML → (through_date or None, header cells, rows as lists of cell text)."""
    table = re.search(r"<table.*?</table>", page, re.S)
    if not table:
        return None, [], []
    rows = [[html.unescape(re.sub(r"<[^>]+>", "", cell)).strip()
             for cell in re.findall(r"<t[hd][^>]*>(.*?)</t[hd]>", row, re.S)]
            for row in re.findall(r"<tr>(.*?)</tr>", table.group(0), re.S)]
    through = None
    stamp = re.search(r"Through Games\s+([A-Za-z]+)\.?\s+(\d{1,2})\s+(\d{4})", page)
    if stamp:
        month, day, year = stamp.groups()
        try:
            through = dt.datetime.strptime(f"{month[:3]} {day} {year}", "%b %d %Y").date()
        except ValueError:
            pass
    return through, (rows[0] if rows else []), rows[1:]


def match_teams(rows, team_stats):
    """NET rows → {team_id: row}, one-to-one; raises if any school can't be placed."""
    by_name = {}
    for t in team_stats:
        by_name.setdefault(_norm(t["short"]), []).append(t)
    out, problems = {}, []
    for row in rows:
        school, conf = row[1], _CONF.get(row[3], row[3])
        pool = [t for t in team_stats if t.get("conf") == conf]
        if school in _OVERRIDES:
            hits = [t for t in pool if t["short"] == _OVERRIDES[school]]
        else:
            hits = [t for t in by_name.get(_norm(_expand(school)), []) if t.get("conf") == conf]
            if len(hits) != 1:      # abbreviations ESPN spells out ("SFA" → "Stephen F. Austin")
                key = _norm(_expand(school))
                scored = sorted(pool, key=lambda t: -max(difflib.SequenceMatcher(None, key, _norm(t["short"])).ratio(),
                                                         difflib.SequenceMatcher(None, key, _norm(t["team"])).ratio()))
                hits = scored[:1]
        if len(hits) != 1:
            problems.append(f"{school} ({row[3]})")
            continue
        tid = hits[0]["team_id"]
        if tid in out:
            problems.append(f"{school} and {out[tid][1]} both → {hits[0]['short']}")
        out[tid] = row
    if problems:
        raise ValueError("NET name matching failed: " + "; ".join(problems))
    return out


def _wl(cell):
    m = re.match(r"(\d+)-(\d+)", cell or "")
    return [int(m.group(1)), int(m.group(2))] if m else [0, 0]


def write_net(season_dir, season, page=None, now=None):
    """Fetch (or take) the NET page and write net.json. Returns the dict, or None if skipped."""
    path = os.path.join(season_dir, "net.json")
    stats_path = os.path.join(season_dir, "team-stats-all.json")
    if not os.path.exists(stats_path):
        print("  net.json  — no team-stats-all.json yet, skipped")
        return None
    if page is None:
        try:
            response = requests.get(NET_URL, headers={"User-Agent": "Mozilla/5.0"}, timeout=30)
            response.raise_for_status()
            page = response.text
        except requests.RequestException as err:
            print(f"  net.json  — fetch failed ({err}); keeping the previous file")
            return None
    through, header, rows = parse_table(page)
    season_start = dt.date(season - 1, 11, 1)
    if not rows or through is None or through < season_start:
        print(f"  net.json  — no {season} NET on the page yet (through={through}); skipped")
        return None
    with open(stats_path) as handle:
        team_stats = json.load(handle)["team_stats"]
    matched = match_teams(rows, team_stats)
    need = ["Rank", "School", "Conf"] + [f"Quad {q}" for q in range(1, 5)]
    if header[:2] != ["Rank", "School"] or header[3:4] != ["Conf"] or any(h not in header for h in need):
        raise ValueError(f"NET table columns changed: {header}")
    out = {"through": through.isoformat(),
           "fetched": (now or dt.datetime.now(dt.timezone.utc)).isoformat(timespec="minutes"),
           "ranks": {str(tid): int(row[0]) for tid, row in matched.items()},
           "quads": {str(tid): [_wl(row[header.index(f"Quad {q}")]) for q in range(1, 5)]
                     for tid, row in matched.items()}}
    with open(path, "w") as handle:
        handle.write(json.dumps(out, separators=(",", ":")))
    print(f"  net.json  — {len(matched)} teams, through {through}")
    return out
