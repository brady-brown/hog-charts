/* Site-wide search (the box in the nav — built by buildSearchNav in common.js, which
 * loads this file on first use). Index: data/search.json (hoglib/search_index.py).
 *
 *   players  name match (+ team words, e.g. "smith arkansas"), ranked by match
 *            quality, then this season / career minutes. Links: player page for his
 *            latest season, plus its Season / Career / Games tabs.
 *   teams    short name, full name or abbreviation. Links: Overview / Games tabs.
 *   games    a query that reads as two teams ("arkansas kentucky", "duke vs unc",
 *            "kansas @ houston") lists their meetings 2021+ and any scheduled one,
 *            from each season's games/index.json (loaded on demand) + upcoming.json.
 */
const SiteSearch = (() => {
  const MAX_PLAYERS = 6, MAX_TEAMS = 4, MAX_GAMES = 10;
  let INDEX = null, indexPromise = null;
  const seasonGames = {};          // season -> Promise<games/index.json>
  let upcomingPromise = null;

  const norm = (s) => String(s ?? "").normalize("NFD").replace(/[̀-ͯ]/g, "")
    .toLowerCase().replace(/&/g, " ").replace(/[^a-z0-9]+/g, " ").trim();

  function load() {
    indexPromise ??= loadJSON("data/search.json").then((d) => {
      if (!d) return null;
      const teams = new Map();
      for (const [id, name, short, abbr, conf, season] of d.teams) {
        teams.set(id, { id, name, short, abbr, conf, season, n: norm(name), ns: norm(short),
                        na: norm(abbr), toks: norm(name).split(" ") });
      }
      const players = d.players.map(([id, name, pos, tid, season, first, minutes]) => ({
        id, name, pos, tid, season, first, minutes, n: norm(name), toks: norm(name).split(" "),
      }));
      INDEX = { seasons: d.seasons, cur: d.seasons[0], teams, teamList: [...teams.values()], players };
      return INDEX;
    });
    return indexPromise;
  }

  // every query token is the start of some word in `toks`
  const allPrefix = (qt, toks) => qt.every((q) => toks.some((t) => t.startsWith(q)));

  function teamScore(t, q, qt) {
    if (t.ns === q || t.na === q || t.n === q) return 1000;
    if (t.ns.startsWith(q)) return 700;
    if (t.n.startsWith(q)) return 600;
    if (allPrefix(qt, t.toks)) return 400;
    return 0;
  }

  function bestTeam(q) {
    const qt = q.split(" ").filter(Boolean);
    let best = null;
    for (const t of INDEX.teamList) {
      const s = teamScore(t, q, qt);
      if (s && (!best || s > best.score || (s === best.score && t.ns.length < best.team.ns.length))) {
        best = { team: t, score: s };
      }
    }
    return best;
  }

  function searchTeams(q, qt) {
    return INDEX.teamList
      .map((t) => ({ t, s: teamScore(t, q, qt) + (t.season === INDEX.cur ? 50 : 0) }))
      .filter((x) => x.s > 50)
      .sort((a, b) => b.s - a.s || a.t.ns.localeCompare(b.t.ns))
      .slice(0, MAX_TEAMS).map((x) => x.t);
  }

  function playerScore(p, q, qt) {
    let s;
    if (p.n === q) s = 1000;
    else if (p.n.startsWith(q)) s = 600;
    else if (allPrefix(qt, p.toks)) s = 400;
    else {
      // name words + team words ("smith arkansas")
      const team = INDEX.teams.get(p.tid);
      if (!team) return 0;
      const nameHits = qt.filter((w) => p.toks.some((t) => t.startsWith(w)));
      if (!nameHits.length) return 0;
      const rest = qt.filter((w) => !nameHits.includes(w));
      if (!rest.length || !rest.every((w) => team.toks.some((t) => t.startsWith(w)) || team.na === w)) return 0;
      // "smith arkansas": Arkansas itself beats Arkansas State / Central Arkansas
      const words = rest.join(" ");
      s = 300 + (team.ns === words || team.na === words ? 150 : 0);
    }
    if (p.season === INDEX.cur) s += 120;
    else if (p.season === INDEX.cur - 1) s += 40;
    return s + 40 * Math.log10(1 + p.minutes);
  }

  function searchPlayers(q, qt) {
    const hits = [];
    for (const p of INDEX.players) {
      const s = playerScore(p, q, qt);
      if (s) hits.push({ p, s });
    }
    return hits.sort((a, b) => b.s - a.s).slice(0, MAX_PLAYERS).map((x) => x.p);
  }

  // Two teams? Split on vs / at / @, else try every split of the words.
  function matchup(raw) {
    const sep = raw.match(/^(.+?)\s*(?:\s(?:vs\.?|v\.?|versus|at)\s|@)\s*(.+)$/i);
    const pairs = [];
    if (sep) pairs.push([norm(sep[1]), norm(sep[2])]);
    else {
      const w = norm(raw).split(" ").filter(Boolean);
      for (let i = 1; i < w.length; i++) pairs.push([w.slice(0, i).join(" "), w.slice(i).join(" ")]);
    }
    let best = null;
    for (const [l, r] of pairs) {
      if (!l || !r) continue;
      const a = bestTeam(l), b = bestTeam(r);
      if (!a || !b || a.team.id === b.team.id || a.score < 600 || b.score < 600) continue;
      const s = Math.min(a.score, b.score);
      if (!best || s > best.s) best = { a: a.team, b: b.team, s };
    }
    return best;
  }

  async function meetings(a, b) {
    const ids = new Set([a.id, b.id]);
    const both = (x, y) => ids.has(x) && ids.has(y) && x !== y;
    const out = [];
    await Promise.all(INDEX.seasons.map(async (season) => {
      seasonGames[season] ??= loadJSON(`data/${season}/games/index.json`);
      const index = await seasonGames[season];
      for (const [g, d, away, ap, home, hp] of index?.games ?? []) {
        if (both(away, home)) out.push({ g, d, season, away, home, ap, hp, final: true });
      }
    }));
    upcomingPromise ??= loadJSON(`data/${INDEX.cur}/games/upcoming.json`);
    const up = await upcomingPromise;
    const finals = new Set(out.map((x) => x.g));
    for (const [g, d, , away, home, neutral] of up?.games ?? []) {
      if (both(away, home) && !finals.has(g)) out.push({ g, d, season: INDEX.cur, away, home, neutral, final: false });
    }
    return out.sort((x, y) => y.d.localeCompare(x.d)).slice(0, MAX_GAMES);
  }

  // ── rendering ─────────────────────────────────────────────────────────────
  const fmtDate = (d) => new Date(`${d}T12:00:00`).toLocaleDateString("en-US",
    { month: "short", day: "numeric", year: "numeric" });
  const teamShort = (id) => INDEX.teams.get(id)?.short ?? "";
  const imgTag = (src, fallback, cls) =>
    `<img class="${cls}" src="${src}" alt="" loading="lazy"` +
    (fallback ? ` onerror="this.onerror=null;this.src='${fallback}'"` : ` onerror="this.style.visibility='hidden'"`) + ">";
  const scopes = (links) => `<span class="ns-scopes">${links.map(([href, label]) =>
    `<a href="${href}">${label}</a>`).join("")}</span>`;

  function playerRow(p) {
    const team = INDEX.teams.get(p.tid);
    const sub = [team?.short, p.pos, p.season !== INDEX.cur ? seasonLabel(p.season) : null].filter(Boolean).join(" · ");
    const href = playerHref(p.id, p.season);
    return `<div class="ns-item" data-href="${href}">
      ${imgTag(playerUrl(p.id), p.tid ? logoUrl(p.tid) : "", "ns-pic")}
      <a class="ns-main" href="${href}"><span class="ns-name">${escHtml(p.name)}</span><span class="ns-sub">${escHtml(sub)}</span></a>
      ${scopes([[playerHref(p.id, p.season, "season"), "Season"], [playerHref(p.id, p.season, "career"), "Career"],
                [playerHref(p.id, p.season, "games"), "Games"]])}
    </div>`;
  }

  function teamRow(t) {
    const href = teamHref(t.id, t.season);
    return `<div class="ns-item" data-href="${href}">
      ${imgTag(logoUrl(t.id), "", "ns-logo")}
      <a class="ns-main" href="${href}"><span class="ns-name">${escHtml(t.name)}</span><span class="ns-sub">${escHtml(t.conf ?? "")}</span></a>
      ${scopes([[teamHref(t.id, t.season, "overview"), "Overview"], [teamHref(t.id, t.season, "games"), "Games"]])}
    </div>`;
  }

  function gameRow(m) {
    const href = gameHref(m.g, m.season);
    let text;
    if (m.final) {
      const [w, l] = m.ap > m.hp ? [[m.away, m.ap], [m.home, m.hp]] : [[m.home, m.hp], [m.away, m.ap]];
      text = `${escHtml(teamShort(w[0]))} ${w[1]}, ${escHtml(teamShort(l[0]))} ${l[1]}`;
    } else {
      text = `${escHtml(teamShort(m.away))} ${m.neutral ? "vs" : "@"} ${escHtml(teamShort(m.home))}`;
    }
    return `<div class="ns-item ns-game" data-href="${href}">
      <span class="ns-logos">${imgTag(logoUrl(m.away), "", "ns-logo sm")}${imgTag(logoUrl(m.home), "", "ns-logo sm")}</span>
      <a class="ns-main" href="${href}"><span class="ns-name">${text}</span><span class="ns-sub">${fmtDate(m.d)}</span></a>
    </div>`;
  }

  const group = (label, rows) => rows.length ? `<div class="ns-group">${label}</div>${rows.join("")}` : "";

  // ── wiring ────────────────────────────────────────────────────────────────
  function attach(input, panel, onClose) {
    let seq = 0, hi = -1;
    const items = () => [...panel.querySelectorAll(".ns-item")];
    const setHi = (i) => {
      const list = items();
      hi = list.length ? (i + list.length) % list.length : -1;
      list.forEach((el, j) => el.classList.toggle("hi", j === hi));
      if (hi >= 0) list[hi].scrollIntoView({ block: "nearest" });
    };
    const close = () => { panel.hidden = true; hi = -1; onClose?.(); };

    async function run() {
      const raw = input.value.trim();
      const id = ++seq;
      if (norm(raw).length < 2) { panel.hidden = true; panel.innerHTML = ""; return; }
      if (!(await load()) || id !== seq) return;
      const q = norm(raw), qt = q.split(" ");
      const pair = matchup(raw);
      const players = searchPlayers(q, qt);
      const teams = pair ? [pair.a, pair.b] : searchTeams(q, qt);
      const render = (games) => {
        if (id !== seq) return;
        const html = group("Games", (games ?? []).map(gameRow)) + group("Teams", teams.map(teamRow))
                   + group("Players", players.map(playerRow));
        panel.innerHTML = html;
        panel.hidden = !html;
        setHi(html ? 0 : -1);
      };
      render(null);
      if (pair) render(await meetings(pair.a, pair.b));
    }

    let timer = null;
    input.addEventListener("input", () => { clearTimeout(timer); timer = setTimeout(run, 90); });
    input.addEventListener("focus", () => { load(); if (input.value.trim()) run(); });
    input.addEventListener("keydown", (e) => {
      if (e.key === "ArrowDown") { e.preventDefault(); setHi(hi + 1); }
      else if (e.key === "ArrowUp") { e.preventDefault(); setHi(hi - 1); }
      else if (e.key === "Enter") {
        const el = items()[hi];
        if (el) { e.preventDefault(); goTo(el.dataset.href); }
      } else if (e.key === "Escape") { input.blur(); close(); }
    });
    panel.addEventListener("mousemove", (e) => {
      const el = e.target.closest(".ns-item");
      if (el) setHi(items().indexOf(el));
    });
    document.addEventListener("click", (e) => {
      if (!panel.hidden && !panel.contains(e.target) && e.target !== input
          && !e.target.closest(".nav-search")) close();
    });
    run();
  }

  return { attach, load };
})();
