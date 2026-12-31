// Shared utilities for MBB Stats

const logoUrl   = (id) => `https://a.espncdn.com/i/teamlogos/ncaa/500/${id}.png`;
// Small gray national rank beside a rating (Off/Def on the team page + Team Stats).
const natRank   = (rank) => rank == null ? "" : `<small class="nat-rank">${rank}</small>`;
// A game's tip time in the viewer's own time zone, labelled with it ("7:00 PM CST"),
// so nobody has to guess whose clock the site means.
const gameTime = (iso) => new Date(iso).toLocaleTimeString("en-US",
  { hour: "numeric", minute: "2-digit", timeZoneName: "short" });
const playerUrl = (id) => `https://a.espncdn.com/i/headshots/mens-college-basketball/players/full/${id}.png`;

// Team/player name → URL slug. MUST stay identical to the Python slugify() in
// build_site.py / build_scout.py — per-team JSON filenames depend on it.
function slugify(s) {
  return String(s).toLowerCase().replace(/[^a-z0-9]+/g, "-").replace(/^-|-$/g, "");
}

// Season end-year → display label, e.g. 2026 → "2025–26".
function seasonLabel(s) {
  return `${s - 1}–${String(s).slice(2)}`;
}

// fetch() wrapper — returns parsed JSON or null on error
// Browsers revalidate every file on every load (see build_site _headers), so a
// deploy shows up right away. Bumping this changes every data URL, which also
// evicts copies cached under an older, longer policy (2026-11-05: the old
// hour-long live / year-long past-season caching).
const DATA_VERSION = "2026-11-05";

async function loadJSON(path) {
  try {
    if (path.startsWith("data/")) path += (path.includes("?") ? "&" : "?") + "v=" + DATA_VERSION;
    const r = await fetch(path);
    if (!r.ok) throw new Error(`${r.status} ${r.statusText}`);
    return r.json();
  } catch (e) {
    console.error("loadJSON failed:", path, e);
    return null;
  }
}

// Lazy-load Plotly (4.6MB) on first use instead of eagerly in every <head>.
// Only the shot-density chart needs it, and only after a card/modal opens.
// Returns a promise resolving to window.Plotly; caches so it loads once.
let _plotlyPromise = null;
function ensurePlotly() {
  if (window.Plotly) return Promise.resolve(window.Plotly);
  if (_plotlyPromise) return _plotlyPromise;
  _plotlyPromise = new Promise((resolve, reject) => {
    const s = document.createElement("script");
    s.src = "https://cdn.plot.ly/plotly-2.35.2.min.js";
    s.charset = "utf-8";
    s.onload = () => resolve(window.Plotly);
    s.onerror = () => { _plotlyPromise = null; reject(new Error("Plotly failed to load")); };
    document.head.appendChild(s);
  });
  return _plotlyPromise;
}

// Show an error banner inside any element
function showError(el, msg) {
  if (typeof el === "string") el = document.getElementById(el);
  if (!el) return;
  el.innerHTML = `<div style="color:var(--t1);padding:24px;font-weight:700">${msg}</div>`;
}

// Matches numpy.interp: clamp outside range, linear interpolation inside.
function interp(x, xs, ys) {
  if (x <= xs[0]) return ys[0];
  if (x >= xs[xs.length - 1]) return ys[ys.length - 1];
  for (let i = 0; i < xs.length - 1; i++) {
    if (x >= xs[i] && x <= xs[i + 1]) {
      const t = (x - xs[i]) / (xs[i + 1] - xs[i]);
      return ys[i] + t * (ys[i + 1] - ys[i]);
    }
  }
  return ys[ys.length - 1];
}

// Sign-aware formatting: "+3.2" / "-1.0"
function fmt(v, decimals = 1) {
  const n = Number(v);
  const s = Math.abs(n).toFixed(decimals);
  return n >= 0 ? `+${s}` : `-${s}`;
}

function fmtPlain(v, decimals = 1) {
  return Number(v).toFixed(decimals);
}

function fmtPct(v, decimals = 1) {
  return v != null ? (Number(v) * 100).toFixed(decimals) : "—";
}

// Default games filter as the season fills in (same rule as hoglib.season.scaled_min_games):
// three games behind the leader, holding at LIVE_MIN_GAMES in the live season so
// slower-scheduled teams aren't hidden; a finished season climbs to its full minimum.
const LIVE_MIN_GAMES = 4;
function scaledMinGames(fullMin, mostPlayed, live) {
  if (!(mostPlayed > 0)) return fullMin;
  let gate = Math.max(1, Math.floor(mostPlayed) - 3);
  if (live) gate = Math.min(gate, LIVE_MIN_GAMES);
  return Math.min(fullMin, gate);
}

// ?embed=1: this page is showing inside another page (the team page's tabs).
// style.css hides the site chrome and the page's own team picker under .embedded.
const EMBEDDED = new URLSearchParams(location.search).get("embed") === "1";
if (EMBEDDED) document.documentElement.classList.add("embedded");

// ── Links between pages (single source of truth) ────────────────────────────
// Every player name goes to his page, every team name to its page, and a game
// to its chart. Build them here so the URLs match everywhere.
//   *Href(...)  → URL string
//   *Link(...)  → <a> markup. stopPropagation so a link inside a clickable row
//                 doesn't also fire the row; target=_top so a link inside an
//                 embedded page (the team page's tabs) leaves the frame.
const qs = (o) => Object.entries(o).filter(([, v]) => v != null && v !== "").map(([k, v]) => `${k}=${encodeURIComponent(v)}`).join("&");
const playerHref    = (id, season, tab) => `player.html?${qs({ id, season, tab })}`;
const teamHref      = (id, season, tab) => `team.html?${qs({ id, season, tab })}`;
const gameChartHref = (id, game) => `game-chart.html?${qs({ id, game })}`;            // live season only
const teamGameChartHref = (team, game) => `team-game-chart.html?${qs({ team, game })}`; // live season only
// A game's page on the Games tab (every season). player narrows the chart to him
// and highlights his box-score row. Every game list on the site opens this.
const gameHref = (game, season, player) => `games.html?${qs({ game, season, player })}`;

// "@" before a road opponent, "vs" at home or on a neutral floor (game-file "n": 1).
const venueMark = (g) => (g.ha === "away" && !g.n ? "@" : "vs");

function escHtml(s) {
  return String(s ?? "").replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");
}
function linkHtml(href, text, cls = "team-link", title = "") {
  return `<a class="${cls}" href="${href}"${EMBEDDED ? ' target="_top"' : ""}${title ? ` title="${escHtml(title)}"` : ""}`
       + ` onclick="event.stopPropagation()">${text}</a>`;
}
// Phones show a compact name in pinned table columns: "Jordan Smith Jr." → "J. Smith Jr.",
// a team's school name instead of school + mascot. .nm-full / .nm-short swap in style.css.
function shortPlayerName(name) {
  const words = String(name ?? "").trim().split(/\s+/);
  return words.length > 1 ? `${words[0][0]}. ${words.slice(1).join(" ")}` : String(name ?? "");
}
function nameLabel(name, short) {
  const full = escHtml(name ?? "—");
  return short && short !== name ? `<span class="nm-full">${full}</span><span class="nm-short">${escHtml(short)}</span>` : full;
}
function playerLink(id, name, season, short) {
  return id == null ? nameLabel(name, short) : linkHtml(playerHref(id, season), nameLabel(name, short));
}
function teamLink(id, name, season, short) {
  return id == null ? nameLabel(name, short) : linkHtml(teamHref(id, season), nameLabel(name, short));
}
// Small court icon that opens a game's shot chart (player or team version).
const CHART_ICON = `<svg viewBox="0 0 24 24" width="15" height="15" fill="none" stroke="currentColor" stroke-width="1.8" aria-hidden="true"><rect x="3" y="3" width="18" height="18" rx="2"/><path d="M3 12h18"/><circle cx="12" cy="12" r="3"/><path d="M8 3v3a4 4 0 0 0 8 0V3"/><path d="M8 21v-3a4 4 0 0 1 8 0v3"/></svg>`;
function chartLink(href, title = "Shot chart") {
  return linkHtml(href, CHART_ICON, "chart-link", title);
}
// Follow a link from script (a row click) — out of the frame when embedded.
function goTo(href) { (EMBEDDED ? window.top : window).location.href = href; }

// ── Canonical address for search engines ────────────────────────────────────
// Tool pages carry a static <link rel="canonical"> in their <head>. Team and
// player pages render from ?id=, so theirs is set here: the extensionless path
// (Cloudflare Pages redirects *.html to it) with only ?id= — the same URL the
// sitemap lists (hoglib/sitemap.py), whatever season/tab the visitor picked.
(function setCanonical() {
  if (document.querySelector('link[rel="canonical"]')) return;
  const page = location.pathname.replace(/\.html$/, "").split("/").pop();
  const id = new URLSearchParams(location.search).get("id");
  if (!["team", "player"].includes(page) || !id) return;
  const link = document.createElement("link");
  link.rel = "canonical";
  link.href = `https://mbbstats.com/${page}?id=${encodeURIComponent(id)}`;
  document.head.appendChild(link);
})();

// ── Site navigation (single source of truth) ────────────────────────────────
// The link list lives here so adding/renaming a page is a one-line edit instead
// of touching every HTML file. Each page's <nav> ships with only the brand
// anchor; populateNav() injects these links after it at load. data-page matches
// markActiveNav()'s filename check (space-separated for a hub + its sub-pages).
const NAV_LINKS = [
  { href: "index.html",          label: "Home" },
  { href: "games.html",          label: "Games" },
  { href: "prediction.html",     label: "Predictor" },
  { href: "net-ratings.html",    label: "Team Stats" },
  { href: "player-stats.html",   label: "Player Stats" },
  { href: "lineup-stats.html",   label: "Lineups", page: "lineup-stats.html lineup-builder.html" },
  { href: "postseason.html",     label: "Postseason", months: [3, 4] },   // tournament season only
];
// Glossary is linked from the footer (FOOTER_LINES) instead of the nav.

function populateNav() {
  const nav = document.querySelector("nav");
  if (!nav || nav.querySelector("a[data-page]")) return;   // absent or already built
  const brand = nav.querySelector(".nav-brand");
  const frag = document.createDocumentFragment();
  const month = new Date().getMonth() + 1;
  const here = location.pathname.split("/").pop();
  NAV_LINKS.filter(link => !link.months || link.months.includes(month) || link.href === here).forEach(link => {
    const a = document.createElement("a");
    a.href = link.href;
    a.dataset.page = link.page || link.href;
    a.textContent = link.label;
    frag.appendChild(a);
  });
  if (brand && brand.nextSibling) nav.insertBefore(frag, brand.nextSibling);
  else nav.appendChild(frag);
}

// Mark the nav link for the current page active
function markActiveNav() {
  const page = location.pathname.replace(/\/$/, "").split("/").pop() || "index.html";
  document.querySelectorAll("nav a[data-page]").forEach(a => {
    // data-page may list several pages (a hub + its sub-pages) space-separated.
    if (a.dataset.page.split(/\s+/).includes(page)) a.classList.add("active");
  });
}

// Build a responsive nav: wrap the page links in a collapsible panel and add a
// hamburger toggle for phones. Done in JS so every page's <nav> markup is the
// single existing flat list — no per-page edits needed.
function buildResponsiveNav() {
  const nav = document.querySelector("nav");
  if (!nav || nav.querySelector(".nav-toggle")) return;

  const links = [...nav.querySelectorAll("a:not(.nav-brand)")];
  if (!links.length) return;

  const panel = document.createElement("div");
  panel.className = "nav-links";
  links.forEach(a => panel.appendChild(a));

  const toggle = document.createElement("button");
  toggle.className = "nav-toggle";
  toggle.type = "button";
  toggle.setAttribute("aria-label", "Toggle menu");
  toggle.setAttribute("aria-expanded", "false");
  toggle.innerHTML = "<span></span><span></span><span></span>";

  nav.appendChild(toggle);
  nav.appendChild(panel);

  const setOpen = (open) => {
    nav.classList.toggle("open", open);
    toggle.setAttribute("aria-expanded", String(open));
  };
  toggle.addEventListener("click", () => setOpen(!nav.classList.contains("open")));
  panel.addEventListener("click", e => { if (e.target.closest("a")) setOpen(false); });
  // Close the menu if the viewport grows back to desktop width.
  window.matchMedia("(min-width: 701px)").addEventListener("change", e => {
    if (e.matches) setOpen(false);
  });
}

// ── Site footer (single source of truth) ────────────────────────────────────
// Attribution + disclaimer. Injected here for the same reason as NAV_LINKS:
// one edit instead of nine HTML files. Logos and headshots are hotlinked from
// ESPN's CDN rather than copied into site/img/ — keep it that way; the
// disclaimer below describes that arrangement.
const FOOTER_LINES = [
  "All logos and headshots are the property of their respective owners, displayed for identification purposes.",
  "No affiliation with or endorsement by ESPN, the NCAA, or any school.",
  "Data comes from ESPN.com",
];
// Social accounts: shown as icons at the right end of the nav (buildSocialNav)
// and as text links in the footer.
const SOCIAL_LINKS = [
  { href: "https://www.instagram.com/hogcharts/", label: "Instagram", cls: "ig",
    svg: `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" aria-hidden="true"><rect x="2.5" y="2.5" width="19" height="19" rx="5.5"/><circle cx="12" cy="12" r="4.3"/><circle cx="17.6" cy="6.4" r="1.2" fill="currentColor" stroke="none"/></svg>` },
];
const FOOTER_LINKS = [
  { href: "glossary.html", label: "Glossary" },
  ...SOCIAL_LINKS.map(s => ({ href: s.href, label: s.label, external: true })),
];

function buildSocialNav() {
  const nav = document.querySelector("nav");
  if (!nav || !SOCIAL_LINKS.length || nav.querySelector(".nav-social")) return;
  const wrap = document.createElement("div");
  wrap.className = "nav-social";
  wrap.innerHTML = SOCIAL_LINKS.map(s =>
    `<a class="${s.cls}" href="${s.href}" target="_blank" rel="noopener" aria-label="${s.label}" title="${s.label}">${s.svg}</a>`
  ).join("");
  nav.appendChild(wrap);
}

// ── Site search (nav) ───────────────────────────────────────────────────────
// The box is built on every page; js/search.js (the index + matching) loads the
// first time someone uses it. Phones get an icon that opens the box under the nav.
const SEARCH_PLACEHOLDER = "Search for a player, team, or specific game";
const SEARCH_ICON = `<svg viewBox="0 0 24 24" width="18" height="18" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" aria-hidden="true"><circle cx="11" cy="11" r="7"/><path d="m20 20-3.6-3.6"/></svg>`;
let searchScript = null;
function loadSearchScript() {
  searchScript ??= new Promise((resolve, reject) => {
    const s = document.createElement("script");
    s.src = "js/search.js?v=" + DATA_VERSION;
    s.onload = () => resolve(window.SiteSearch ?? SiteSearch);
    s.onerror = reject;
    document.head.appendChild(s);
  });
  return searchScript;
}

function buildSearchNav() {
  const nav = document.querySelector("nav");
  if (!nav || EMBEDDED || nav.querySelector(".nav-search")) return;
  const wrap = document.createElement("div");
  wrap.className = "nav-search";
  wrap.innerHTML = `
    <button type="button" class="ns-open" aria-label="Search">${SEARCH_ICON}</button>
    <div class="ns-box">
      <span class="ns-icon">${SEARCH_ICON}</span>
      <input type="search" class="ns-input" placeholder="${SEARCH_PLACEHOLDER}" aria-label="${SEARCH_PLACEHOLDER}"
             autocomplete="off" autocorrect="off" autocapitalize="off" spellcheck="false">
      <div class="ns-panel" hidden></div>
    </div>`;
  const social = nav.querySelector(".nav-social");
  nav.insertBefore(wrap, social ?? null);
  const input = wrap.querySelector(".ns-input"), panel = wrap.querySelector(".ns-panel");
  let attached = false;
  const start = () => {
    if (attached) return;
    attached = true;
    loadSearchScript().then(S => S.attach(input, panel, () => nav.classList.remove("search-open")))
      .catch(() => { attached = false; });
  };
  input.addEventListener("focus", start, { once: false });
  input.addEventListener("pointerdown", start);
  wrap.querySelector(".ns-open").addEventListener("click", () => {
    const open = !nav.classList.contains("search-open");
    nav.classList.toggle("search-open", open);
    nav.classList.remove("open");                       // close the hamburger menu
    if (open) { start(); input.focus(); }
  });
  // "/" jumps to search from anywhere that isn't already a text field.
  document.addEventListener("keydown", e => {
    if (e.key !== "/" || e.metaKey || e.ctrlKey || e.altKey) return;
    const t = e.target;
    if (t.isContentEditable || /^(INPUT|TEXTAREA|SELECT)$/.test(t.tagName)) return;
    e.preventDefault();
    if (getComputedStyle(wrap.querySelector(".ns-open")).display !== "none") nav.classList.add("search-open");
    start(); input.focus(); input.select();
  });
}

function buildFooter() {
  if (document.querySelector("footer.site-footer")) return;
  const footer = document.createElement("footer");
  footer.className = "site-footer";
  const links = FOOTER_LINKS.map(l =>
    l.external ? `<a href="${l.href}" target="_blank" rel="noopener">${l.label}</a>` : `<a href="${l.href}">${l.label}</a>`
  ).join(" · ");
  footer.innerHTML = `<p>${links}</p>` + FOOTER_LINES.map(line => `<p>${line}</p>`).join("");
  document.body.appendChild(footer);
}

// ── Searchable select ───────────────────────────────────────────────────────
// Upgrades a native <select> into a type-to-filter combobox WITHOUT changing the
// markup contract: the <select> stays in the DOM as the source of truth, so all
// existing code (sel.value reads, "change" listeners) keeps working. Picking an
// option sets sel.value and dispatches a real "change" event.
//
// It self-gates on option count (only activates at >= threshold) and watches the
// <select> with a MutationObserver, so selects that are populated *after* load
// (most of ours are) upgrade automatically once their options arrive — and small
// dropdowns (season, position, class) are left as plain native selects.
const SS_THRESHOLD = 15;

function makeSearchable(sel, threshold = SS_THRESHOLD) {
  if (sel._ssInit) return;
  sel._ssInit = true;

  const wrap  = document.createElement("div");
  wrap.className = "ss-wrap";
  const input = document.createElement("input");
  input.type = "text"; input.className = "ss-input"; input.autocomplete = "off";
  input.setAttribute("role", "combobox");
  input.style.display = "none";   // hidden until activated (small selects stay native)
  const list  = document.createElement("div");
  list.className = "ss-list"; list.style.display = "none";

  sel.parentNode.insertBefore(wrap, sel.nextSibling);
  wrap.appendChild(sel); wrap.appendChild(input); wrap.appendChild(list);

  // Placeholder when nothing is selected — derived from the field's <label>.
  const labelEl = sel.id ? document.querySelector(`label[for="${sel.id}"]`) : null;
  const basePlaceholder = labelEl ? `Search ${labelEl.textContent.trim().toLowerCase()}…` : "Search…";

  let active = false, items = [], filtered = [], hi = -1;

  const selectedLabel = () => {
    const o = sel.options[sel.selectedIndex];
    return o ? o.textContent : "";
  };
  const readOptions = () => {
    items = [...sel.options].map(o => ({ value: o.value, label: o.textContent }));
  };
  // The input stays EMPTY (a real search bar); the current pick lives in the
  // placeholder so you still see what's selected. An empty value (e.g. the
  // "All teams" option) falls back to the generic "Search …" placeholder.
  function syncDisplay() {
    input.value = "";
    input.placeholder = sel.value !== "" ? selectedLabel() : basePlaceholder;
    input.disabled = sel.disabled;
  }
  function setActive(on) {
    active = on;
    sel.style.display   = on ? "none" : "";
    input.style.display = on ? "" : "none";
  }
  function refresh() {
    readOptions();
    setActive(items.length >= threshold);   // enforce display every time, not just on change
    if (active) syncDisplay();
  }
  function openList(q = "") {
    const ql = q.toLowerCase();
    filtered = items.filter(it => it.label.toLowerCase().includes(ql));
    list.innerHTML = filtered.length
      ? filtered.map((it, i) =>
          `<div class="ss-opt${it.value === sel.value ? " sel" : ""}" data-i="${i}">${it.label}</div>`).join("")
      : `<div class="ss-empty">No matches</div>`;
    list.style.display = ""; hi = -1;
  }
  const closeList = () => { list.style.display = "none"; input.value = ""; };
  function markHi() {
    [...list.children].forEach((c, i) => c.classList.toggle("hi", i === hi));
    if (hi >= 0 && list.children[hi]) list.children[hi].scrollIntoView({ block: "nearest" });
  }
  function choose(it) {
    if (!it) return;
    sel.value = it.value; list.style.display = "none";
    syncDisplay();
    // Fire BOTH events: a native <select> emits "input" and "change" on user
    // selection, and different pages bind to different ones.
    sel.dispatchEvent(new Event("input",  { bubbles: true }));
    sel.dispatchEvent(new Event("change", { bubbles: true }));
  }

  // Empty on focus so you can type immediately; the list shows all options.
  input.addEventListener("focus", () => { if (active) openList(""); });
  input.addEventListener("input", () => openList(input.value));
  input.addEventListener("keydown", e => {
    if (list.style.display === "none" && e.key === "ArrowDown") { openList(input.value); return; }
    if (e.key === "ArrowDown")      { hi = Math.min(hi + 1, filtered.length - 1); markHi(); e.preventDefault(); }
    else if (e.key === "ArrowUp")   { hi = Math.max(hi - 1, 0); markHi(); e.preventDefault(); }
    else if (e.key === "Enter")     { choose(hi >= 0 ? filtered[hi] : (filtered.length === 1 ? filtered[0] : null)); e.preventDefault(); }
    else if (e.key === "Escape")    { closeList(); input.blur(); }
  });
  // mousedown (not click) so it fires before the input loses focus
  list.addEventListener("mousedown", e => {
    const opt = e.target.closest(".ss-opt");
    if (!opt) return;
    e.preventDefault();
    choose(filtered[+opt.dataset.i]);
  });
  document.addEventListener("click", e => { if (!wrap.contains(e.target)) closeList(); });

  sel.addEventListener("change", () => { if (active) syncDisplay(); });
  new MutationObserver(refresh).observe(sel, {
    childList: true, attributes: true, attributeFilter: ["disabled"],
  });
  refresh();
}

function enhanceAllSelects(threshold = SS_THRESHOLD) {
  document.querySelectorAll("select:not([data-no-search])").forEach(s => makeSearchable(s, threshold));
}

// ── Click-to-sort for every table without its own sorting ────────────────────
// Player Stats, Team Stats, Lineup Stats and Postseason sort their data
// themselves (their headers carry data-col); every other table (team page,
// player card, box scores, scout boards, …) sorts here by reordering its rows,
// so row click handlers and data attributes ride along. Numbers sort high →
// low first, text A → Z; click again to flip. Totals rows (.gm-totals) and rows
// with a cell spanning columns (DNP, games ahead) stay put at the bottom.
const SORT_MONTHS = ["jan","feb","mar","apr","may","jun","jul","aug","sep","oct","nov","dec"];
function sortCellValue(text) {
  const t = text.replace(/\s+/g, " ").trim();
  if (!t || t === "—" || t === "-" || /^\d{1,2}:\d{2}\b/.test(t)) return null;   // a tip time: not played yet
  let m;
  if ((m = /^([A-Z][a-z]{2}) (\d{1,2})$/.exec(t)) && SORT_MONTHS.includes(m[1].toLowerCase())) {
    const month = SORT_MONTHS.indexOf(m[1].toLowerCase());
    return ((month + 3) % 12) * 100 + Number(m[2]);           // season order: Oct … Sep
  }
  if ((m = /^([WL]) (\d+) ?[–-] ?(\d+)/.exec(t))) return Number(m[2]) - Number(m[3]);   // W 78–69 → margin
  if ((m = /^(\d+) ?[–-] ?(\d+)$/.exec(t))) return Number(m[1]) - Number(m[2]) / 1e4;   // 11-23, 10–2, 2025–26
  // 12.5, +3, −2.0, 45.3%, #7, 1,204, "+2.6 pts", "24.8 ft"
  const n = /^([+-]?\d+(?:\.\d+)?)(?:%| ?[a-z.]{1,4})?$/i.exec(t.replace(/^#/, "").replace(/^[−–]/, "-").replace(/,/g, ""));
  if (n) return Number(n[1]);
  return t.replace(/^(@|vs\.?) /i, "").replace(/^#\d+ /, "").toLowerCase();   // "@ Kentucky", "#3 Name": by name
}
// The cell under header position `col`, counting colspans; null if the row has a
// spanning cell (it can't line up with one column).
function cellAt(row, col) {
  let at = 0;
  for (const cell of row.cells) {
    if (cell.colSpan > 1) return null;
    if (at === col) return cell;
    at += 1;
  }
  return null;
}
function sortTableBy(th) {
  const table = th.closest("table");
  const headRow = th.parentElement;
  let col = 0;
  for (const c of headRow.cells) { if (c === th) break; col += c.colSpan; }
  const rows = [...table.rows].filter(r => r !== headRow && !r.querySelector("th") &&
                                           r.parentElement === table.rows[table.rows.length - 1].parentElement);
  if (rows.length < 2) return;
  rows.forEach((r, i) => { if (r._sortOrd == null) r._sortOrd = i; });
  const pinned = rows.filter(r => r.classList.contains("gm-totals") || !cellAt(r, col));
  const sortable = rows.filter(r => !pinned.includes(r));
  const vals = new Map(sortable.map(r => [r, sortCellValue(cellAt(r, col).textContent)]));
  // A number column if most of its cells are numbers; the odd text cell in one
  // (a tip time where a score will be) sorts last.
  const present = [...vals.values()].filter(v => v != null);
  const numeric = present.filter(v => typeof v === "number").length * 2 >= present.length;
  if (numeric) vals.forEach((v, r) => { if (typeof v !== "number") vals.set(r, null); });
  const dir = th.classList.contains("sort-desc") ? "asc" : th.classList.contains("sort-asc") ? "desc"
            : numeric ? "desc" : "asc";
  headRow.querySelectorAll("th").forEach(h => h.classList.remove("sort-asc", "sort-desc"));
  th.classList.add(dir === "asc" ? "sort-asc" : "sort-desc");
  sortable.sort((a, b) => {
    let av = vals.get(a), bv = vals.get(b);
    if (av == null || bv == null) return av == null && bv == null ? a._sortOrd - b._sortOrd : av == null ? 1 : -1;
    if (!numeric) { av = String(av); bv = String(bv); }
    const cmp = numeric ? av - bv : av.localeCompare(bv);
    return (dir === "asc" ? cmp : -cmp) || a._sortOrd - b._sortOrd;
  });
  const parent = rows[0].parentElement;
  [...sortable, ...pinned.sort((a, b) => a._sortOrd - b._sortOrd)].forEach(r => parent.appendChild(r));
}
document.addEventListener("click", e => {
  const th = e.target.closest("th");
  if (!th || !th.textContent.trim() || e.target.closest("a, button, input, select")) return;
  const table = th.closest("table");
  if (!table || table.querySelector("th[data-col]") || "nosort" in table.dataset) return;
  sortTableBy(th);
});

document.addEventListener("DOMContentLoaded", () => {
  populateNav();          // inject shared links before the nav is wrapped/marked
  buildResponsiveNav();
  buildSocialNav();       // after the wrap, so the icons stay out of the hamburger panel
  buildSearchNav();       // just left of the social icons
  markActiveNav();
  buildFooter();
  enhanceAllSelects();
});
