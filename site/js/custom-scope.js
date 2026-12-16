/* custom-scope.js — the "Custom" Scope panel shared by Team Stats and Player Stats.

   Owns the panel's markup and styles, the filter state, the date boxes (typing
   changes nothing until "Save date range" or Enter; an empty box falls back to
   its default), the URL (?scope=custom&from=&to=&last=&type=&venue=HA&quad=12,
   dates only when they differ from the defaults), and loading the season's
   split data (splits/team-games.json + the NCAA NET from net.json).

     const cs = CustomScope.create(mountEl, { onChange })
     await cs.load(season, curSeason, baseTeamRows)  → false when no split data
     cs.games()        team-game rows that pass the filter (SplitEngine.games)
     cs.ix             SplitEngine index for the loaded season
     cs.gameIds(tid)   Set of ESPN game ids (strings) a team played in the filter
     cs.quadNote()     "Quadrants use …. " when a quadrant filter is on, else ""
     cs.setNote(text)  the line under the panel
     cs.show(on)       show/hide the panel (syncs the controls when shown)
     cs.readUrl()      true when the URL asks for the custom scope (fills state)
     cs.writeUrl(on)   write (or clear) the custom-scope query string
     cs.invalidate()   forget the loaded season (season select changed)

   onChange fires after any filter edit; the page recomputes and re-renders.
   Needs common.js (loadJSON) and split-engine.js. */
(function (root) {
  "use strict";

  const CSS = `
    .split-panel { background:var(--card); border:1px solid var(--line); border-radius:14px; padding:12px 14px; margin:-2px 0 12px; }
    .sp-row { display:flex; flex-wrap:wrap; align-items:flex-end; gap:10px 16px; margin-top:12px; }
    .sp-row:first-child { margin-top:0; }
    .sp-row:not(.sp-dates) { align-items:center; }
    .sp-row .form-group { margin:0; }
    .sp-save-wrap { flex:0 0 auto; }
    .sp-save-wrap .sp-save { height:100%; min-height:42px; }
    .sp-multi > button.on, .sp-type > button.on { background:var(--t1); color:#fff; }
    .sp-dates input[type="date"] { min-width:150px; }
    .sp-save { background:var(--t1); color:#fff; border:none; border-radius:10px; padding:10px 14px; font:inherit;
      font-size:.85rem; font-weight:700; cursor:pointer; white-space:nowrap; }
    .sp-save:disabled { background:var(--card2); color:var(--dim); cursor:default; }
    .sp-msg { font-size:.78rem; font-weight:600; color:#DC2626; margin-top:6px; }
    .sp-msg:empty { display:none; }
    .sp-note { font-size:.78rem; color:var(--muted); margin-top:8px; }
    .sp-note:empty { display:none; }
    .split-panel .cb-clear {
      background: none; border: none; color: var(--muted); cursor: pointer;
      font-size: .78rem; font-weight: 700; text-decoration: underline; padding: 0;
    }
    .split-panel .cb-clear:hover { color:var(--t1); }
    @media (max-width:760px) {
      .sp-dates .form-group { flex:1 1 40%; min-width:0; }
      .sp-dates input[type="date"] { min-width:0; }
      .sp-save-wrap { flex:1 1 100%; } .sp-save-wrap label { display:none; } .sp-save-wrap .sp-save { width:100%; }
    }`;

  const HTML = `
    <div class="sp-row">
      <div class="ctl-group"><span class="ctl-label">Games</span>
        <div class="seg sp-type" data-k="type">
          <button data-v="all">All</button><button data-v="reg">Regular</button><button data-v="conf">Conference</button>
          <button data-v="nonconf">Non-Conf</button><button data-v="post">Postseason</button></div></div>
    </div>
    <div class="sp-row sp-dates">
      <div class="form-group narrow"><label>From</label><input type="date" data-k="from"></div>
      <div class="form-group narrow"><label>To</label><input type="date" data-k="to"></div>
      <div class="form-group narrow sp-save-wrap"><label>&nbsp;</label><button type="button" class="sp-save" data-k="save" disabled>Save date range</button></div>
      <div class="form-group narrow"><label>Last N games</label>
        <select data-k="last"><option value="0">All</option><option value="3">3</option><option value="5">5</option>
          <option value="10">10</option><option value="15">15</option></select></div>
    </div>
    <div class="sp-msg" data-k="msg"></div>
    <div class="sp-row">
      <div class="ctl-group"><span class="ctl-label">Venue</span>
        <div class="seg sp-multi" data-k="venues">
          <button data-v="H">Home</button><button data-v="A">Away</button><button data-v="N">Neutral</button></div></div>
      <div class="ctl-group"><span class="ctl-label">Opponent</span>
        <div class="seg sp-multi" data-k="quads">
          <button data-v="1">Quad 1</button><button data-v="2">Quad 2</button><button data-v="3">Quad 3</button><button data-v="4">Quad 4</button></div></div>
      <button type="button" class="cb-clear" data-k="reset">Reset</button>
    </div>
    <div class="sp-note" data-k="note"></div>`;

  const URL_KEYS = ["scope", "from", "to", "last", "type", "venue", "quad"];
  const todayET = () => new Date().toLocaleDateString("en-CA", { timeZone: "America/New_York" });
  const blank = () => ({ from: "", to: "", lastN: 0, type: "all", venues: null, quads: null });

  function create(el, { onChange }) {
    if (!document.getElementById("custom-scope-css")) {
      const s = document.createElement("style"); s.id = "custom-scope-css"; s.textContent = CSS;
      document.head.appendChild(s);
    }
    el.classList.add("split-panel");
    el.innerHTML = HTML;
    const $ = (k) => el.querySelector(`[data-k="${k}"]`);
    const fromEl = $("from"), toEl = $("to"), saveEl = $("save"), msgEl = $("msg");

    const cs = {
      state: blank(), def: { from: "", to: "" }, ix: null, net: null, netFrom: null, season: null,

      async load(season, curSeason, baseTeams) {
        if (cs.season === season && cs.ix) return true;
        const [games, net] = await Promise.all([
          loadJSON(`data/${season}/splits/team-games.json`).catch(() => null),
          loadJSON(`data/${season}/net.json`).catch(() => null)]);
        if (!games?.games?.length || !baseTeams?.length) return false;
        cs.ix = SplitEngine.index(games); cs.season = season;
        if (net?.ranks) {
          cs.net = net.ranks;
          cs.netFrom = `NCAA NET through ${new Date(net.through + "T12:00:00").toLocaleDateString("en-US", { month: "short", day: "numeric" })}`;
        } else {
          cs.net = Object.fromEntries(baseTeams.map((r) => [r.team_id, r.rank]));
          cs.netFrom = "this site's ranks (no NET for this season)";
        }
        const d = cs.ix.dates, last = d[d.length - 1];
        cs.def = { from: d[0], to: season === curSeason ? (todayET() > last ? todayET() : last) : last };
        if (!cs.state.from) cs.state.from = cs.def.from;
        if (!cs.state.to) cs.state.to = cs.def.to;
        if (!el.hidden) sync();      // a season switch with the panel open: show the new dates
        return true;
      },
      invalidate() { cs.ix = null; cs.season = null; cs.state.from = cs.state.to = ""; },
      games() { return SplitEngine.games(cs.ix, cs.state, cs.net); },
      gameIds(tid) {
        if (!cs.ix?.ids) return null;
        return new Set(cs.games().filter((r) => r.tid === Number(tid)).map((r) => cs.ix.ids[r.gi]));
      },
      quadNote() { return cs.state.quads ? `Quadrants use ${cs.netFrom}. ` : ""; },
      setNote(text) { $("note").textContent = text; },
      show(on) { el.hidden = !on; if (on) sync(); },

      readUrl() {
        const q = new URLSearchParams(location.search);
        if (!["custom", "split"].includes(q.get("scope"))) return false;
        const set = (v, num) => (v ? new Set([...v].map((c) => (num ? +c : c))) : null);
        cs.state = { from: q.get("from") || "", to: q.get("to") || "", lastN: +(q.get("last") || 0),
                     type: q.get("type") || "all", venues: set(q.get("venue")), quads: set(q.get("quad"), true) };
        return true;
      },
      writeUrl(on) {
        const q = new URLSearchParams(location.search), S = cs.state;
        for (const k of URL_KEYS) q.delete(k);
        if (on) {
          q.set("scope", "custom");
          if (S.from && S.from !== cs.def.from) q.set("from", S.from);
          if (S.to && S.to !== cs.def.to) q.set("to", S.to);
          if (S.lastN) q.set("last", S.lastN);
          if (S.type !== "all") q.set("type", S.type);
          if (S.venues) q.set("venue", [...S.venues].join(""));
          if (S.quads) q.set("quad", [...S.quads].join(""));
        }
        const qs = q.toString();
        history.replaceState(null, "", location.pathname + (qs ? "?" + qs : "") + location.hash);
      },
    };

    function sync() {
      const S = cs.state;
      fromEl.value = S.from; toEl.value = S.to; saveEl.disabled = true; msgEl.textContent = "";
      $("last").value = String(S.lastN);
      $("type").querySelectorAll("button").forEach((b) => b.classList.toggle("on", b.dataset.v === S.type));
      for (const [k, num] of [["venues", 0], ["quads", 1]])
        $(k).querySelectorAll("button").forEach((b) => b.classList.toggle("on", !!S[k]?.has(num ? +b.dataset.v : b.dataset.v)));
    }
    const changed = () => { sync(); onChange(); };

    const pending = () => { saveEl.disabled = fromEl.value === cs.state.from && toEl.value === cs.state.to; msgEl.textContent = ""; };
    const saveDates = () => {
      const from = fromEl.value || cs.def.from, to = toEl.value || cs.def.to;
      if (from > to) { msgEl.textContent = "The start date is after the end date."; return; }
      cs.state.from = from; cs.state.to = to; changed();
    };
    for (const box of [fromEl, toEl]) {
      box.addEventListener("input", pending); box.addEventListener("change", pending);
      box.addEventListener("keydown", (e) => { if (e.key === "Enter") saveDates(); });
    }
    saveEl.addEventListener("click", saveDates);
    $("last").addEventListener("change", (e) => { cs.state.lastN = +e.target.value; changed(); });
    $("type").addEventListener("click", (e) => {
      const b = e.target.closest("button"); if (!b) return;
      cs.state.type = b.dataset.v; changed();
    });
    for (const [k, num] of [["venues", 0], ["quads", 1]])
      $(k).addEventListener("click", (e) => {
        const b = e.target.closest("button"); if (!b) return;
        const v = num ? +b.dataset.v : b.dataset.v, set = new Set(cs.state[k] ?? []);
        set.has(v) ? set.delete(v) : set.add(v);
        cs.state[k] = set.size ? set : null; changed();
      });
    $("reset").addEventListener("click", () => {
      cs.state = { ...blank(), ...cs.def }; changed();
    });
    return cs;
  }

  root.CustomScope = { create };
})(typeof window !== "undefined" ? window : globalThis);
