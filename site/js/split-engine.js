/* ════════════════════════════════════════════════════════════════════════
   split-engine.js — Team Stats for ANY slice of games, computed in the browser.

   Consumes data/{season}/splits/team-games.json (hoglib/splits.py):
     dates : ["2026-11-03", ...]
     stats : ["pts","fgm","fga","tpm","tpa","ftm","fta","orb","drb","trb","ast","stl","blk","tov"]
     games : [date_index, flags, home_id, away_id, ...home stats, ...away stats]
             flags: 1 neutral site · 2 conference game · 4 postseason
   D-I vs D-I games only (the games the ratings use).

   Opponent adjustment ("option B"): a team's own play comes only from the games
   in the slice, but each opponent is rated by its full-season Off/Def (the base
   team-stats-all.json rows). That is one pass of predictor.calculate_adjusted_
   efficiency with the opponents held at their season values — stable even for
   a last-5 slice, where re-solving inside the slice would go circular.

   Quadrants follow the NCAA (men's): the opponent's current NET rank and where
   the game was played.
       Quad 1: home 1-30,    neutral 1-50,    away 1-75
       Quad 2: home 31-75,   neutral 51-100,  away 76-135
       Quad 3: home 76-160,  neutral 101-200, away 136-240
       Quad 4: everything below

   API
     SplitEngine.index(payload)                → ix
     SplitEngine.games(ix, filter, netRanks)   → team-game rows that pass the filter
     SplitEngine.table(rows, baseRows)         → rows shaped like team-stats-*.json
     filter = { from, to,            // "YYYY-MM-DD", inclusive; either may be null
                type,                // "all" | "reg" | "post" | "conf" | "nonconf"
                venues,              // Set of "H" | "A" | "N", or null = all
                quads,               // Set of 1..4, or null = all
                lastN }              // per team, after the other filters; 0/null = all
   ════════════════════════════════════════════════════════════════════════ */
const SplitEngine = (() => {
  "use strict";
  const NEUTRAL = 1, CONFERENCE = 2, POSTSEASON = 4;
  const SOS_HOME_EDGE_PTS = 3.5;                       // build_player_stats.py
  const QUAD_CUTS = { H: [30, 75, 160], N: [50, 100, 200], A: [75, 135, 240] };

  function index(payload) {
    const k = payload.stats.length, at = Object.fromEntries(payload.stats.map((s, i) => [s, i]));
    const byTeam = new Map();
    const push = (tid, row) => { if (!byTeam.has(tid)) byTeam.set(tid, []); byTeam.get(tid).push(row); };
    payload.games.forEach((g, gi) => {
      const [di, flags, home, away] = g;
      const hs = g.slice(4, 4 + k), as = g.slice(4 + k, 4 + 2 * k);
      const date = payload.dates[di], neutral = flags & NEUTRAL;
      push(home, { gi, date, flags, tid: home, opp: away, venue: neutral ? "N" : "H", own: hs, vs: as });
      push(away, { gi, date, flags, tid: away, opp: home, venue: neutral ? "N" : "A", own: as, vs: hs });
    });
    for (const rows of byTeam.values()) rows.sort((a, b) => (a.date < b.date ? -1 : a.date > b.date ? 1 : a.gi - b.gi));
    return { byTeam, at, dates: payload.dates, season: payload.season };
  }

  function quad(oppRank, venue) {
    if (oppRank == null) return null;
    const c = QUAD_CUTS[venue];
    return oppRank <= c[0] ? 1 : oppRank <= c[1] ? 2 : oppRank <= c[2] ? 3 : 4;
  }

  function typeOk(flags, type) {
    const post = flags & POSTSEASON, conf = (flags & CONFERENCE) && !post;
    switch (type) {
      case "reg": return !post;
      case "post": return !!post;
      case "conf": return !!conf;
      case "nonconf": return !post && !conf;
      default: return true;
    }
  }

  function games(ix, f = {}, netRanks = null) {
    const out = [];
    for (const rows of ix.byTeam.values()) {
      let keep = rows.filter((r) =>
        (!f.from || r.date >= f.from) && (!f.to || r.date <= f.to) &&
        typeOk(r.flags, f.type) &&
        (!f.venues || f.venues.has(r.venue)) &&
        (!f.quads || f.quads.has(quad(netRanks?.[r.opp], r.venue))));
      if (f.lastN > 0) keep = keep.slice(-f.lastN);
      out.push(...keep);
    }
    return out;
  }

  const div = (a, b) => (b ? a / b : null);
  const r1 = (v) => (v == null || !isFinite(v) ? null : Math.round(v * 10) / 10);
  const r2 = (v) => (v == null || !isFinite(v) ? null : Math.round(v * 100) / 100);
  const r3 = (v) => (v == null || !isFinite(v) ? null : Math.round(v * 1000) / 1000);

  function rankBy(rows, key, desc) {
    const vals = rows.map((r) => r[key]).filter((v) => v != null).sort((a, b) => (desc ? b - a : a - b));
    for (const r of rows) r[key.replace("_eff", "_rank").replace("net_rank", "rank")] =
      r[key] == null ? null : vals.findIndex((v) => v === r[key]) + 1;   // "min" ties, like pandas
  }

  // Team-game rows → one row per team, keyed like team-stats-*.json.
  function table(rows, baseRows, ix) {
    const base = new Map(baseRows.map((b) => [b.team_id, b]));
    const S = ix.at, poss = (s) => s[S.fga] + 0.44 * s[S.fta] - s[S.orb] + s[S.tov];
    const teamPace = baseRows.map((b) => b.pace).filter((v) => v != null);
    const league = teamPace.reduce((a, b) => a + b, 0) / (teamPace.length || 1);
    const allPoss = rows.map((r) => poss(r.own)).filter((p) => p > 0);
    // The solve's "100" is only a reference level; the builder's 10 passes settle near the
    // league's raw efficiency, so anchor to the base table's mean (shifts Off and Def
    // equally — Net is unchanged) to keep custom numbers on the same scale.
    const effs = baseRows.flatMap((b) => [b.off_eff, b.def_eff]).filter((v) => v != null);
    const level = effs.length ? effs.reduce((a, b) => a + b, 0) / effs.length : 100;
    const homeEdge = allPoss.length ? SOS_HOME_EDGE_PTS / (allPoss.reduce((a, b) => a + b, 0) / allPoss.length) * 100 : 0;

    const acc = new Map();
    for (const r of rows) {
      const me = base.get(r.tid), op = base.get(r.opp);
      if (!me || !op) continue;
      let a = acc.get(r.tid);
      if (!a) acc.set(r.tid, a = { n: 0, w: 0, l: 0, own: new Array(ix.at.tov + 1).fill(0), vs: new Array(ix.at.tov + 1).fill(0),
                                   poss: 0, oppPoss: 0, adjO: 0, adjD: 0, adjN: 0, sos: 0, sosN: 0, pace: 0, paceN: 0 });
      a.n++; r.own[S.pts] > r.vs[S.pts] ? a.w++ : a.l++;
      r.own.forEach((v, i) => { a.own[i] += v; }); r.vs.forEach((v, i) => { a.vs[i] += v; });
      const p = poss(r.own), q = poss(r.vs);
      a.poss += p; a.oppPoss += q;
      if (p > 0) {                                   // calculate_adjusted_efficiency, one pass
        a.adjO += r.own[S.pts] / p * 100 + (level - op.def_eff);
        a.adjD += r.vs[S.pts] / p * 100 + (level - op.off_eff);
        a.adjN++;
      }
      if (op.net_eff != null) {                      // SOS: opponent Net, shifted for venue
        a.sos += op.net_eff + (r.venue === "H" ? -homeEdge : r.venue === "A" ? homeEdge : 0); a.sosN++;
      }
      if (p > 0 && q > 0 && op.pace) { a.pace += ((p + q) / 2) * league / op.pace; a.paceN++; }   // adjusted tempo
    }

    const out = [];
    for (const [tid, a] of acc) {
      const b = base.get(tid), o = a.own, v = a.vs;
      const off = a.adjN ? a.adjO / a.adjN : null, def = a.adjN ? a.adjD / a.adjN : null;
      out.push({
        team: b.team, short: b.short, team_id: tid, conf: b.conf, record: `${a.w}–${a.l}`,
        net_eff: off != null ? r1(off - def) : null, off_eff: r1(off), def_eff: r1(def),
        sos: a.sosN ? r1(a.sos / a.sosN) : null, home_court: b.home_court, games: a.n,
        pace: a.paceN ? r1(a.pace / a.paceN) : r1(div(a.poss + a.oppPoss, 2 * a.n)),
        ppg: r1(o[S.pts] / a.n), rpg: r1(o[S.trb] / a.n), apg: r1(o[S.ast] / a.n),
        spg: r1(o[S.stl] / a.n), bpg: r1(o[S.blk] / a.n), tpg: r1(o[S.tov] / a.n),
        fg: r3(div(o[S.fgm], o[S.fga])), fg3: r3(div(o[S.tpm], o[S.tpa])), ft: r3(div(o[S.ftm], o[S.fta])),
        efg: r3(div(o[S.fgm] + 0.5 * o[S.tpm], o[S.fga])), ts: r3(div(o[S.pts], 2 * (o[S.fga] + 0.44 * o[S.fta]))),
        par3: r3(div(o[S.tpa], o[S.fga])), ftr: r3(div(o[S.fta], o[S.fga])),
        opp_efg: r3(div(v[S.fgm] + 0.5 * v[S.tpm], v[S.fga])), opp_fg3: r3(div(v[S.tpm], v[S.tpa])),
        opp_par3: r3(div(v[S.tpa], v[S.fga])), opp_ftr: r3(div(v[S.fta], v[S.fga])),
        tovp: r1(100 * div(o[S.tov], a.poss)), opp_tovp: r1(100 * div(v[S.tov], a.oppPoss)),
        orbp: r1(100 * div(o[S.orb], o[S.orb] + v[S.drb])), drbp: r1(100 * div(o[S.drb], o[S.drb] + v[S.orb])),
        astp: r1(100 * div(o[S.ast], o[S.fgm])), ast_to: r2(div(o[S.ast], o[S.tov])),
        ppp: r1(100 * div(o[S.pts], a.poss)), opp_ppp: r1(100 * div(v[S.pts], a.oppPoss)),
      });
    }
    rankBy(out, "net_eff", true); rankBy(out, "off_eff", true); rankBy(out, "def_eff", false);
    return out.sort((x, y) => (x.rank ?? 1e9) - (y.rank ?? 1e9));
  }

  return { index, games, table, quad };
})();
if (typeof module !== "undefined") module.exports = SplitEngine;
