"""make_leaders.py — a graphic of one stat's highest and lowest D-I teams or players.

    python make_leaders.py pace                      # top 5 + bottom 5 in pace, min 10 games
    python make_leaders.py "3p%" --power             # power-conference teams only
    python make_leaders.py def --conf SEC            # one conference (repeat --conf for more)
    python make_leaders.py efg --top-net 50          # among the top 50 in Net rating
    python make_leaders.py tov% --ncaa-net 25        # among the NCAA NET top 25 (live season)
    python make_leaders.py ppg --scope conf --count 3 --season 2025
    python make_leaders.py --list                    # every stat name it knows

    python make_leaders.py ppg --players             # players: top 5 + bottom 5 in points per game
    python make_leaders.py "3p%" --players --conf SEC --class freshman
    python make_leaders.py usg --players --team Arkansas --count 3 --min-mpg 10
    python make_leaders.py --list --players          # every player stat name

Filters stack (a team must pass all of them):
    --power             ACC, Big 12, Big East, Big Ten, SEC (edit POWER below to change)
    --conf NAME         a conference, as Team Stats names it ("SEC", "Big Ten", "Mountain West"…)
    --top-net N         top N in Net rating (the site's adjusted net rating, all D-I)
    --ncaa-net N        top N in the NCAA NET (current season only)
    --min-games N       games played in the scope (default 10)
    --scope             all (default) | reg | conf | nonconf | post — same files as Team Stats

With --players, those filters apply to the player's team, plus:
    --team NAME         one team ("Arkansas", "Duke"…; repeat for more)
    --pos G|F|C         position group, as Player Stats groups them
    --class NAME        freshman | sophomore | junior | senior (or fr / so / jr / sr)
    --min-mpg N         minutes per game (default 15, like Player Stats)
    --min-att N         shooting stats also need attempts per game (defaults in QUALIFY below;
                        --min-att 0 turns it off)

"Highest" is the largest value and "Lowest" the smallest, whatever the stat
(for Def, the lowest is the best defense). --only top|bottom draws one list.
Title and labels: --title / --label override the defaults.

Reads main's latest data (like make_posts.py; --local reads this checkout's
site/data) and saves the PNG to ~/Desktop/MBB Stats Posts/Leaders/.
Needs playwright (python -m playwright install chromium) and network for fonts/logos.
"""
import argparse
import base64
import datetime as dt
import functools
import json
import os
import re
import subprocess
import sys
import threading
from http.server import ThreadingHTTPServer

from make_posts import KitHandler, REF, REPO, ROOT, SITE, git
from hoglib.home import EASTERN

OUT_DIR = os.path.expanduser("~/Desktop/MBB Stats Posts/Leaders")
POWER = ["ACC", "Big 12", "Big East", "Big Ten", "SEC"]
SCOPE_FILE = {"all": "team-stats-all.json", "reg": "team-stats.json", "conf": "team-stats-conf.json",
              "nonconf": "team-stats-nonconf.json", "post": "team-stats-post.json"}
PLAYER_FILE = {s: f.replace("team-stats", "player-stats") for s, f in SCOPE_FILE.items()}
CLASSES = {"fr": "Freshman", "so": "Sophomore", "jr": "Junior", "sr": "Senior"}
CLASS_ABBR = {v: k.capitalize() + "." for k, v in CLASSES.items()}       # Junior → Jr.

# key → (name on the graphic, format, extra names you can type)
# format: "pct" (stored 0–1, shown as %), "p1" (already a percent), "1" / "2" / "0" decimals,
# "s1" signed, "ft" feet
STATS = {
    "net_eff":  ("Net Rating", "s1", ["net", "adj net", "net rating"]),
    "off_eff":  ("Offensive Rating", "1", ["off", "ortg", "offense", "adj off"]),
    "def_eff":  ("Defensive Rating", "1", ["def", "drtg", "defense", "adj def"]),
    "sos":      ("Strength of Schedule", "s1", ["sos"]),
    "net_ppp":  ("Raw Net Rating", "s1", ["raw net"]),
    "ppp":      ("Points per 100 Possessions", "1", ["raw off", "pts/100", "pts 100"]),
    "opp_ppp":  ("Points Allowed per 100 Possessions", "1", ["raw def", "d pts/100", "opp pts/100"]),
    "pace":     ("Pace", "1", ["tempo", "possessions"]),
    "ppg":      ("Points per Game", "1", ["pts", "points"]),
    "opp_ppg":  ("Points Allowed per Game", "1", ["d ppg", "opp pts", "points allowed"]),
    "tpm_pg":   ("3-Pointers Made per Game", "1", ["3pm", "threes"]),
    "opp_tpm_pg": ("Opponent 3-Pointers Made per Game", "1", ["d 3pm"]),
    "rpg":      ("Rebounds per Game", "1", ["reb", "rebounds"]),
    "opp_rpg":  ("Opponent Rebounds per Game", "1", ["d rpg", "d reb"]),
    "apg":      ("Assists per Game", "1", ["ast", "assists"]),
    "opp_apg":  ("Opponent Assists per Game", "1", ["d apg", "d ast"]),
    "spg":      ("Steals per Game", "1", ["stl", "steals"]),
    "opp_spg":  ("Opponent Steals per Game", "1", ["d spg", "d stl"]),
    "bpg":      ("Blocks per Game", "1", ["blk", "blocks"]),
    "opp_bpg":  ("Opponent Blocks per Game", "1", ["d bpg", "d blk"]),
    "tpg":      ("Turnovers per Game", "1", ["tov", "turnovers"]),
    "opp_tpg":  ("Opponent Turnovers per Game", "1", ["d tov", "forced turnovers"]),
    "tpm_100":  ("3-Pointers Made per 100 Possessions", "1", ["3pm/100"]),
    "reb_100":  ("Rebounds per 100 Possessions", "1", ["reb/100"]),
    "ast_100":  ("Assists per 100 Possessions", "1", ["ast/100"]),
    "stl_100":  ("Steals per 100 Possessions", "1", ["stl/100"]),
    "blk_100":  ("Blocks per 100 Possessions", "1", ["blk/100"]),
    "pts_tot":  ("Total Points", "0", ["total pts"]),
    "tpm_tot":  ("Total 3-Pointers Made", "0", ["total 3pm"]),
    "reb_tot":  ("Total Rebounds", "0", ["total reb"]),
    "ast_tot":  ("Total Assists", "0", ["total ast"]),
    "stl_tot":  ("Total Steals", "0", ["total stl"]),
    "blk_tot":  ("Total Blocks", "0", ["total blk"]),
    "tov_tot":  ("Total Turnovers", "0", ["total tov"]),
    "ts":       ("True Shooting %", "pct", ["ts%", "true shooting"]),
    "efg":      ("Effective FG %", "pct", ["efg%"]),
    "fg":       ("Field Goal %", "pct", ["fg%"]),
    "fg3":      ("3-Point %", "pct", ["3p%", "3pt%", "three point %"]),
    "ft":       ("Free Throw %", "pct", ["ft%"]),
    "par3":     ("3-Point Attempt Rate", "pct", ["3par", "3pa rate"]),
    "ftr":      ("Free Throw Rate", "pct", ["free throw rate"]),
    "d2":       ("Average 2PA Distance", "ft", ["2pa dist", "2pa distance"]),
    "d3":       ("Average 3PA Distance", "ft", ["3pa dist", "3pa distance"]),
    "tovp":     ("Turnover %", "p1", ["tov%", "to%", "turnover rate"]),
    "orbp":     ("Offensive Rebound %", "p1", ["orb%", "oreb%"]),
    "astp":     ("Assist %", "p1", ["ast%"]),
    "ast_to":   ("Assist-to-Turnover Ratio", "2", ["a:to", "a/to", "ast/to"]),
    "opp_efg":  ("Opponent Effective FG %", "pct", ["d efg%", "opp efg%"]),
    "opp_fg3":  ("Opponent 3-Point %", "pct", ["d 3p%", "opp 3p%"]),
    "opp_par3": ("Opponent 3-Point Attempt Rate", "pct", ["d 3par"]),
    "opp_ftr":  ("Opponent Free Throw Rate", "pct", ["d ftr"]),
    "opp_d2":   ("Opponent Average 2PA Distance", "ft", ["d 2pa dist"]),
    "opp_d3":   ("Opponent Average 3PA Distance", "ft", ["d 3pa dist"]),
    "opp_tovp": ("Opponent Turnover %", "p1", ["d tov%", "forced tov%"]),
    "drbp":     ("Defensive Rebound %", "p1", ["drb%", "dreb%"]),
}


# Player stats, same layout as STATS. Keys are Player Stats' (player-stats-*.json).
PLAYER_STATS = {
    "ppg":    ("Points per Game", "1", ["pts", "points"]),
    "rpg":    ("Rebounds per Game", "1", ["reb", "rebounds"]),
    "apg":    ("Assists per Game", "1", ["ast", "assists"]),
    "spg":    ("Steals per Game", "1", ["stl", "steals"]),
    "bpg":    ("Blocks per Game", "1", ["blk", "blocks"]),
    "tpg":    ("Turnovers per Game", "1", ["tov", "turnovers"]),
    "pm_pg":  ("Plus-Minus per Game", "s1", ["+/-", "plus minus", "plus-minus", "pm"]),
    "mpg":    ("Minutes per Game", "1", ["min", "minutes"]),
    "fg3m":   ("3-Pointers Made per Game", "1", ["3pm", "threes"]),
    "fg3a":   ("3-Point Attempts per Game", "1", ["3pa"]),
    "fg2m":   ("2-Pointers Made per Game", "1", ["2pm"]),
    "fg2a":   ("2-Point Attempts per Game", "1", ["2pa"]),
    "fgmpg":  ("Field Goals Made per Game", "1", ["fgm"]),
    "fgapg":  ("Field Goal Attempts per Game", "1", ["fga"]),
    "ftmpg":  ("Free Throws Made per Game", "1", ["ftm"]),
    "ftapg":  ("Free Throw Attempts per Game", "1", ["fta"]),
    "pts":    ("Total Points", "0", ["total pts", "total points"]),
    "tpm":    ("Total 3-Pointers Made", "0", ["total 3pm"]),
    "reb":    ("Total Rebounds", "0", ["total reb"]),
    "ast":    ("Total Assists", "0", ["total ast"]),
    "stl":    ("Total Steals", "0", ["total stl"]),
    "blk":    ("Total Blocks", "0", ["total blk"]),
    "tov":    ("Total Turnovers", "0", ["total tov"]),
    "pm":     ("Total Plus-Minus", "s0", ["total +/-", "total pm"]),
    "min":    ("Total Minutes", "0", ["total min"]),
    "ts":     ("True Shooting %", "pct", ["ts%", "true shooting"]),
    "efg":    ("Effective FG %", "pct", ["efg%"]),
    "fg":     ("Field Goal %", "pct", ["fg%"]),
    "fg3":    ("3-Point %", "pct", ["3p%", "3pt%", "three point %"]),
    "ft":     ("Free Throw %", "pct", ["ft%"]),
    "par3":   ("3-Point Attempt Rate", "pct", ["3par", "3pa rate"]),
    "ftr":    ("Free Throw Rate", "pct", ["ftr", "free throw rate"]),
    "resp":   ("Points Responsible %", "pct", ["resp%", "points responsible"]),
    "usg":    ("Usage Rate", "p1", ["usg%", "usage"]),
    "astp":   ("Assist %", "p1", ["ast%"]),
    "tovp":   ("Turnover %", "p1", ["tov%", "to%"]),
    "orbp":   ("Offensive Rebound %", "p1", ["orb%", "oreb%"]),
    "drbp":   ("Defensive Rebound %", "p1", ["drb%", "dreb%"]),
    "trbp":   ("Total Rebound %", "p1", ["trb%", "reb%"]),
    "stlp":   ("Steal %", "p1", ["stl%"]),
    "blkp":   ("Block %", "p1", ["blk%"]),
    "astdp":  ("Assisted FG %", "p1", ["ast'd%", "astd%", "assisted%"]),
    "rimr":   ("Rim Attempt Share", "p1", ["rim%", "rim rate"]),
    "midr":   ("Mid-Range Attempt Share", "p1", ["mid%", "mid rate"]),
    "thr3r":  ("3-Point Attempt Share", "p1", ["3pa%", "three share"]),
    "d2":     ("Average 2PA Distance", "ft", ["2pa dist", "2pa distance"]),
    "d3":     ("Average 3PA Distance", "ft", ["3pa dist", "3pa distance"]),
    "on_off": ("On/Off", "s1", ["on/off", "onoff"]),
}
# Shooting stats also need volume: stat → (per-game attempts key, default floor).
QUALIFY = {"ts": ("fgapg", 5), "efg": ("fgapg", 5), "fg": ("fgapg", 5), "fg3": ("fg3a", 2.5), "ft": ("ftapg", 2),
           "par3": ("fgapg", 5), "ftr": ("fgapg", 5), "rimr": ("fgapg", 5), "midr": ("fgapg", 5),
           "thr3r": ("fgapg", 5), "astdp": ("fgmpg", 2)}
ATT_LABEL = {"fgapg": "FGA", "fg3a": "3PA", "ftapg": "FTA", "fgmpg": "FGM"}


def pos_group(pos):
    """Player Stats' grouping: anything with Center → C, Forward → F, else G."""
    p = (pos or "").lower()
    return "C" if "center" in p else "F" if "forward" in p else "G"


def find_stat(text, registry=STATS):
    t = text.strip().lower()
    for key, (name, _, aliases) in registry.items():
        if t in (key, name.lower(), *aliases):
            return key
    close = [k for k, (n, _, a) in registry.items() if t in k or t in n.lower() or any(t in x for x in a)]
    hint = f" Did you mean: {', '.join(close[:6])}?" if close else ""
    which = " --players" if registry is PLAYER_STATS else ""
    sys.exit(f'Unknown stat "{text}".{hint} (python make_leaders.py --list{which} shows them all)')


def fmt(value, kind):
    if kind == "pct":
        return f"{value * 100:.1f}%"
    if kind == "p1":
        return f"{value:.1f}%"
    if kind == "ft":
        return f"{value:.1f} ft"
    if kind in ("s1", "s0"):
        return ("+" if value >= 0 else "−") + f"{abs(value):.{int(kind[1])}f}"
    return f"{value:.{int(kind)}f}"


def read_json(path, local):
    """site/data/<path> from main (default) or this checkout. None if it isn't there."""
    if local:
        full = os.path.join(SITE, "data", path)
        return json.load(open(full)) if os.path.exists(full) else None
    try:
        return json.loads(git("show", f"{REF}:site/data/{path}"))
    except subprocess.CalledProcessError:
        return None


def pick(args):
    if not args.local:
        git("fetch", "--quiet", REPO, f"+main:{REF}")   # a named ref, as in make_posts.py
    seasons = read_json("seasons.json", args.local)
    season = args.season or seasons[0]
    live = season == seasons[0]
    # Team Stats always supplies the team side (names, conferences, Net rating),
    # in this scope for team leaders, the All-games file for player leaders.
    data = read_json(f"{season}/{SCOPE_FILE['all' if args.players else args.scope]}", args.local)
    if not data:
        sys.exit(f"No {SCOPE_FILE[args.scope]} for {season}.")
    teams = data["team_stats"]
    by_net = sorted((t for t in teams if t.get("net_eff") is not None), key=lambda t: -t["net_eff"])
    net_rank = {t["team_id"]: i + 1 for i, t in enumerate(by_net)}

    # Team filters → the set of team ids that pass (players are kept by their team).
    ok, notes = {t["team_id"] for t in teams}, []
    if args.power:
        ok &= {t["team_id"] for t in teams if t.get("conf") in POWER}; notes.append("Power conferences")
    if args.conf:
        known = {t.get("conf").lower(): t.get("conf") for t in teams if t.get("conf")}
        confs = []
        for c in args.conf:
            if c.lower() not in known:
                sys.exit(f'No conference "{c}". Conferences: {", ".join(sorted(known.values()))}')
            confs.append(known[c.lower()])
        ok &= {t["team_id"] for t in teams if t.get("conf") in confs}; notes.append(" / ".join(confs))
    if args.team:
        names = {}
        for t in teams:
            for k in {t["short"], t["team"]}:
                names.setdefault(k.lower(), t)
        picked = []
        for want in args.team:
            t = names.get(want.lower())
            if not t:
                close = sorted({x["short"] for x in teams if want.lower() in x["team"].lower()})[:8]
                sys.exit(f'No team "{want}".' + (f" Did you mean: {', '.join(close)}?" if close else ""))
            picked.append(t)
        ok &= {t["team_id"] for t in picked}; notes.append(" / ".join(t["short"] for t in picked))
    if args.top_net:
        ok &= {tid for tid, r in net_rank.items() if r <= args.top_net}
        notes.append(f"Net rating top {args.top_net}")
    if args.ncaa_net:
        net = read_json(f"{season}/net.json", args.local) if live else None
        if not net:
            sys.exit("No NCAA NET for that season (it's saved for the current season only).")
        ok &= {int(k) for k, v in net["ranks"].items() if v <= args.ncaa_net}
        notes.append(f"NCAA NET top {args.ncaa_net}")
    if args.scope != "all":
        notes.insert(0, {"reg": "Regular season", "conf": "Conference games", "nonconf": "Non-conference",
                         "post": "Postseason"}[args.scope])

    if args.players:
        pdata = read_json(f"{season}/{PLAYER_FILE[args.scope]}", args.local)
        if not pdata:
            sys.exit(f"No {PLAYER_FILE[args.scope]} for {season}.")
        short = {t["team_id"]: t["short"] for t in teams}
        pool = [p for p in pdata["players"] if p.get("tid") in ok]
        if args.pos:
            pool = [p for p in pool if pos_group(p.get("pos")) == args.pos]
            notes.append({"G": "Guards", "F": "Forwards", "C": "Centers"}[args.pos])
        if args.klass:
            pool = [p for p in pool if p.get("exp") == args.klass]
            notes.append({"Freshman": "Freshmen"}.get(args.klass, args.klass + "s"))
        pool = [p for p in pool if (p.get("gp") or 0) >= args.min_games and (p.get("mpg") or 0) >= args.min_mpg
                and p.get(args.stat) is not None]
        notes.append(f"Min {args.min_games} games")
        if args.min_mpg:
            notes.append(f"{args.min_mpg:g} MPG")
        if args.stat in QUALIFY:
            att, floor = QUALIFY[args.stat]
            floor = floor if args.min_att is None else args.min_att
            if floor:
                pool = [p for p in pool if (p.get(att) or 0) >= floor]
                notes.append(f"{floor:g} {ATT_LABEL[att]}/g")
        name, kind, _ = PLAYER_STATS[args.stat]
        row = lambda i, p: {"rank": i + 1, "tid": p["tid"], "name": p["n"],
                            "sub": "  ·  ".join(filter(None, [short.get(p["tid"], p.get("t")), pos_group(p.get("pos")),
                                                              CLASS_ABBR.get(p.get("exp"))])),
                            "value": fmt(p[args.stat], kind)}
        who = "players"
    else:
        pool = [t for t in teams if t["team_id"] in ok
                and (t.get("games") or 0) >= args.min_games and t.get(args.stat) is not None]
        notes.append(f"Min {args.min_games} games")
        name, kind, _ = STATS[args.stat]
        row = lambda i, t: {"rank": i + 1, "tid": t["team_id"], "name": t.get("short") or t["team"],
                            "conf": t.get("conf"), "record": t.get("record"), "value": fmt(t[args.stat], kind)}
        who = "teams"
    if not pool:
        sys.exit(f"No {who} pass those filters.")

    ranked = sorted(pool, key=lambda t: -t[args.stat])
    n = min(args.count, len(ranked))
    top = [row(i, t) for i, t in enumerate(ranked[:n])]
    # Lowest first, and never anyone already in the top list (a small pool splits between them).
    bottom = [row(i, t) for i, t in list(enumerate(ranked))[max(n, len(ranked) - n):]][::-1]
    sections = []
    if args.only != "bottom":
        sections.append({"head": "Highest", "rows": top})
    if args.only != "top" and bottom:
        sections.append({"head": "Lowest", "rows": bottom})
    spec = {"label": args.label or " · ".join(notes), "title": args.title or name, "sections": sections,
            "day": dt.datetime.now(EASTERN).date().isoformat() if live else None,
            "season": f"{season - 1}–{str(season)[2:]}"}
    return spec, len(ranked), season, who


def render(spec):
    from playwright.sync_api import sync_playwright
    KitHandler.data_dir = os.path.join(SITE, "data")      # the card reads no data; the nav script may ask
    server = ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(KitHandler, directory=SITE))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    errors = []
    try:
        with sync_playwright() as pw:
            browser = pw.chromium.launch()
            page = browser.new_page(timezone_id="America/New_York")
            page.on("pageerror", lambda e: errors.append(str(e)))
            page.goto(f"http://127.0.0.1:{server.server_address[1]}/leader-card.html")
            page.wait_for_function("window.LEADER_READY === true")
            png = page.evaluate("(spec) => window.drawLeaders(spec)", spec)
            browser.close()
    finally:
        server.shutdown()
    for e in errors:
        print("page error:", e, file=sys.stderr)
    return base64.b64decode(png.split(",", 1)[1])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stat", nargs="?", help='stat to rank, e.g. pace, "3p%%", def, efg, tov%%')
    ap.add_argument("--players", action="store_true", help="rank players instead of teams")
    ap.add_argument("--list", action="store_true", help="list every stat name and exit (with --players: player stats)")
    ap.add_argument("--power", action="store_true", help=f"power conferences only ({', '.join(POWER)})")
    ap.add_argument("--conf", action="append", metavar="NAME", help="one conference (repeat for more)")
    ap.add_argument("--top-net", type=int, metavar="N", help="top N teams in Net rating")
    ap.add_argument("--ncaa-net", type=int, metavar="N", help="top N teams in the NCAA NET (current season)")
    ap.add_argument("--team", action="append", metavar="NAME", help="players: one team (repeat for more)")
    ap.add_argument("--pos", type=str.upper, choices=["G", "F", "C"], help="players: position group")
    ap.add_argument("--class", dest="klass", metavar="NAME", help="players: freshman | sophomore | junior | senior")
    ap.add_argument("--min-games", type=int, default=10, metavar="N", help="games played (default 10)")
    ap.add_argument("--min-mpg", type=float, default=15, metavar="N", help="players: minutes per game (default 15)")
    ap.add_argument("--min-att", type=float, metavar="N", help="players: attempts per game for shooting stats")
    ap.add_argument("--scope", choices=list(SCOPE_FILE), default="all", help="which games (default all)")
    ap.add_argument("--count", type=int, default=5, metavar="N", help="teams or players per list (default 5)")
    ap.add_argument("--only", choices=["top", "bottom"], help="draw just one list")
    ap.add_argument("--season", type=int, help="season end year, e.g. 2025 (default: current)")
    ap.add_argument("--title", help="big title (default: the stat's name)")
    ap.add_argument("--label", help="small label across the top (default: the filters)")
    ap.add_argument("--local", action="store_true", help="use this checkout's site/data, not main")
    ap.add_argument("--out", default=OUT_DIR, help=f"output folder (default: {OUT_DIR})")
    ap.add_argument("--open", action="store_true", help="open the PNG when done")
    args = ap.parse_args()
    registry = PLAYER_STATS if args.players else STATS
    if args.list:
        for key, (name, _, aliases) in registry.items():
            print(f"  {key:11s} {name:38s} {', '.join(aliases)}")
        return
    if not args.stat:
        ap.error("give a stat (python make_leaders.py --list shows them)")
    if not args.players and (args.team or args.pos or args.klass):
        ap.error("--team, --pos and --class are for --players")
    if args.klass:
        k = args.klass.strip().lower().rstrip(".")
        args.klass = CLASSES.get(k) or next((v for v in CLASSES.values() if v.lower() == k), None)
        if not args.klass:
            ap.error("--class is freshman, sophomore, junior or senior (fr / so / jr / sr)")
    args.stat = find_stat(args.stat, registry)

    spec, pool_size, season, who = pick(args)
    png = render(spec)
    os.makedirs(args.out, exist_ok=True)
    tag = "-".join(filter(None, [
        "players" if args.players else "", args.stat, args.scope if args.scope != "all" else "",
        "power" if args.power else "", *(re.sub(r"\W+", "", c).lower() for c in args.conf or []),
        *(re.sub(r"\W+", "", t).lower() for t in args.team or []), args.pos or "",
        (args.klass or "").lower(),
        f"topnet{args.top_net}" if args.top_net else "", f"ncaanet{args.ncaa_net}" if args.ncaa_net else "",
        args.only or ""]))
    stamp = spec["day"] or str(season)
    path = os.path.join(args.out, f"{stamp} {tag}.png")
    with open(path, "wb") as fh:
        fh.write(png)
    print(f"{registry[args.stat][0]} · {pool_size} {who} pass the filters")
    for sec in spec["sections"]:
        print(f"  {sec['head']}: " + ", ".join(f"{r['name']} {r['value']}" for r in sec["rows"]))
    print(f"→ {path}")
    if args.open:
        subprocess.run(["open", path])


if __name__ == "__main__":
    main()
