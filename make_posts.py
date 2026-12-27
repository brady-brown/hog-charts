"""make_posts.py — render the daily post kit into a folder you can browse.

    python make_posts.py                 # today's kit from main's latest data
    python make_posts.py --day 2026-12-20  # results from that day (slate only if still upcoming)
    python make_posts.py --local         # use this checkout's site/data instead of main
    python make_posts.py --open          # open the gallery when done

Fetches main (the nightly commits the newest data there), copies the data the kit
needs into a temp folder, rebuilds home.json with this branch's hoglib/home.py
(so the upset rule here applies even before it is deployed), then opens
site/post-kit.html in a headless browser and saves every graphic as a PNG:

    ~/Desktop/MBB Stats Posts/{post date}/{group}/NN name.png
    ~/Desktop/MBB Stats Posts/{post date}/index.html   (gallery of everything)
    ~/Desktop/MBB Stats Posts/index.html               (every day's kit)

Needs playwright (python -m playwright install chromium) and network for fonts/logos.
"""
import argparse
import base64
import datetime as dt
import functools
import html
import io
import json
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
import threading
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer

from hoglib.home import EASTERN, write_home

ROOT = os.path.dirname(os.path.abspath(__file__))
SITE = os.path.join(ROOT, "site")
REPO = "https://github.com/brady-brown/hog-charts.git"
REF = "refs/remotes/postkit/main"
OUT_ROOT = os.path.expanduser("~/Desktop/MBB Stats Posts")


def git(*args, binary=False):
    env = {**os.environ, "GIT_TERMINAL_PROMPT": "0"}
    out = subprocess.run(["git", "-c", "credential.helper=", *args], cwd=ROOT, env=env,
                         check=True, capture_output=True)
    return out.stdout if binary else out.stdout.decode()


def stage_data(dest, local):
    """Copy what post-kit.html reads into dest/data (from main, or from this checkout)."""
    if local:
        seasons = json.load(open(os.path.join(SITE, "data", "seasons.json")))
    else:
        # A named ref, not FETCH_HEAD: an editor's background fetch can overwrite FETCH_HEAD.
        git("fetch", "--quiet", REPO, f"+main:{REF}")
        seasons = json.loads(git("show", f"{REF}:site/data/seasons.json"))
    season = seasons[0]
    paths = ["site/data/seasons.json", "site/data/shots", f"site/data/{season}/games"] + [
        f"site/data/{season}/{name}.json"
        for name in ("home", "team-stats-all", "predictor", "player-stats-all", "rank-history")]
    if local:
        for p in paths:
            src, dst = os.path.join(ROOT, p), os.path.join(dest, p)
            if os.path.isdir(src):
                shutil.copytree(src, dst)
            elif os.path.exists(src):
                os.makedirs(os.path.dirname(dst), exist_ok=True)
                shutil.copy2(src, dst)
    else:
        blob = git("archive", "--format=tar", REF, *paths, binary=True)
        with tarfile.open(fileobj=io.BytesIO(blob)) as tar:
            tar.extractall(dest, filter="data")
    return season, os.path.join(dest, "site", "data")


class KitHandler(SimpleHTTPRequestHandler):
    """Serves site/ but answers /data/... from the staged data folder."""
    data_dir = None

    def translate_path(self, path):
        clean = path.split("?", 1)[0].split("#", 1)[0]
        if clean.startswith("/data/"):
            return os.path.join(self.data_dir, clean[len("/data/"):].lstrip("/"))
        return super().translate_path(path)

    def log_message(self, *args):
        pass


def render(data_dir, out_dir):
    from playwright.sync_api import sync_playwright
    KitHandler.data_dir = data_dir
    server = ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(KitHandler, directory=SITE))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{server.server_address[1]}/post-kit.html"
    errors, saved = [], []
    try:
        with sync_playwright() as pw:
            browser = pw.chromium.launch()
            # Tip times on the slate cards print in Eastern, whatever this machine's zone.
            page = browser.new_page(viewport={"width": 1400, "height": 1000}, timezone_id="America/New_York")
            page.on("console", lambda m: m.type == "error" and errors.append(m.text))
            page.on("pageerror", lambda e: errors.append(str(e)))
            page.goto(url)
            page.wait_for_function("window.POSTKIT_DONE !== undefined")
            page.evaluate("window.POSTKIT_DONE")
            status = page.inner_text("#pk-status")
            items = page.evaluate("""() => window.POSTKIT_ITEMS.map((it) => ({
                group: it.group, file: it.file, png: it.canvas.toDataURL("image/png") }))""")
            browser.close()
    finally:
        server.shutdown()
    for it in items:
        data = base64.b64decode(it["png"].split(",", 1)[1])
        folder = os.path.join(out_dir, it["group"])
        os.makedirs(folder, exist_ok=True)
        with open(os.path.join(folder, it["file"]), "wb") as fh:
            fh.write(data)
        saved.append((it["group"], it["file"], len(data)))
    return status, saved, errors


def gallery(out_dir, title, status, saved):
    groups = {}
    for group, file, _ in saved:
        groups.setdefault(group, []).append(file)
    parts = [f"""<!DOCTYPE html><html><head><meta charset="utf-8"><title>{html.escape(title)}</title>
<style>
 body {{ font-family: -apple-system, Inter, sans-serif; background:#F6F7FA; color:#111827; margin:24px; }}
 h1 {{ font-size:22px; margin:0 0 4px; }} .st {{ color:#6B7280; margin-bottom:12px; }}
 h2 {{ font-size:17px; margin:28px 0 10px; }}
 .g {{ display:grid; grid-template-columns:repeat(auto-fill,minmax(260px,1fr)); gap:16px; }}
 a {{ color:inherit; text-decoration:none; }} img {{ width:100%; border-radius:10px; border:1px solid #E2E6EE; background:#fff; }}
 .n {{ font-size:12px; color:#4B5563; margin-top:6px; word-break:break-word; }}
</style></head><body><h1>{html.escape(title)}</h1><div class="st">{html.escape(status)}</div>"""]
    for group in sorted(groups):
        parts.append(f"<h2>{html.escape(group)}</h2><div class='g'>")
        for file in groups[group]:
            href = "/".join(map(lambda s: s.replace("%", "%25").replace("#", "%23").replace("?", "%3F"), (group, file)))
            parts.append(f"<a href=\"{html.escape(href)}\" target=\"_blank\"><img src=\"{html.escape(href)}\" loading=\"lazy\">"
                         f"<div class='n'>{html.escape(file)}</div></a>")
        parts.append("</div>")
    parts.append("</body></html>")
    path = os.path.join(out_dir, "index.html")
    with open(path, "w") as fh:
        fh.write("\n".join(parts))
    return path


def day_index(out_root):
    """out_root/index.html: one link per day's kit, newest first."""
    days = sorted((d for d in os.listdir(out_root) if os.path.exists(os.path.join(out_root, d, "index.html"))),
                  reverse=True)
    links = "".join(f'<li><a href="{html.escape(d)}/index.html">{html.escape(d)}</a></li>' for d in days)
    with open(os.path.join(out_root, "index.html"), "w") as fh:
        fh.write(f"""<!DOCTYPE html><html><head><meta charset="utf-8"><title>Post Kits</title>
<style>body {{ font-family:-apple-system, Inter, sans-serif; background:#F6F7FA; color:#111827; margin:24px; }}
li {{ margin:6px 0; font-size:17px; }} a {{ color:#E8590C; }}</style></head>
<body><h1>Post Kits</h1><ul>{links}</ul></body></html>""")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--day", help="results day YYYY-MM-DD (default: the last completed day)")
    ap.add_argument("--local", action="store_true", help="use this checkout's site/data, not main")
    ap.add_argument("--out", default=OUT_ROOT, help=f"output root (default: {OUT_ROOT})")
    ap.add_argument("--open", action="store_true", help="open the gallery when done")
    args = ap.parse_args()

    now = None
    if args.day:
        day = dt.date.fromisoformat(args.day)
        now = dt.datetime.combine(day + dt.timedelta(days=1), dt.time(9, 0), EASTERN)
    with tempfile.TemporaryDirectory(prefix="postkit-") as tmp:
        season, data_dir = stage_data(tmp, args.local)
        write_home(os.path.join(data_dir, str(season)), None, now=now)
        home = json.load(open(os.path.join(data_dir, str(season), "home.json")))
        out_dir = os.path.join(args.out, home["today"])
        if os.path.isdir(out_dir):
            shutil.rmtree(out_dir)                    # a rerun replaces that day's kit
        os.makedirs(out_dir)
        status, saved, errors = render(data_dir, out_dir)
    path = gallery(out_dir, f"Post Kit · {home['today']}", status, saved)
    day_index(args.out)
    print(status)
    print(f"{len(saved)} graphics → {out_dir}")
    for group, file, size in saved:
        flag = "  (looks empty?)" if size < 20000 else ""
        print(f"  {group}/{file}{flag}")
    for e in errors:
        print("page error:", e, file=sys.stderr)
    if args.open:
        subprocess.run(["open", path])


if __name__ == "__main__":
    main()
