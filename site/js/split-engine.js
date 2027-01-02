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

   Players: data/{season}/splits/player-games.json rows
     [game_index, side (0 home / 1 away), athlete_id, ...stats] are joined to the
   team games that pass the filter, then rated the way build_site.py's
   build_player_stats_json does it (season-total approximations — the stint
   and on/off columns can't be rebuilt from these rows, so they come back null).

   API
     SplitEngine.index(payload)                → ix
     SplitEngine.players(ix, playerPayload, teamRows, basePlayers, baseTeams)
                                               → rows shaped like player-stats-*.json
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
    const byTeam = new Map(), gameTeams = payload.games.map((g) => [g[2], g[3]]);
    const push = (tid, row) => { if (!byTeam.has(tid)) byTeam.set(tid, []); byTeam.get(tid).push(row); };
    payload.games.forEach((g, gi) => {
      const [di, flags, home, away] = g;
      const hs = g.slice(4, 4 + k), as = g.slice(4 + k, 4 + 2 * k);
      const date = payload.dates[di], neutral = flags & NEUTRAL;
      push(home, { gi, date, flags, tid: home, opp: away, venue: neutral ? "N" : "H", own: hs, vs: as });
      push(away, { gi, date, flags, tid: away, opp: home, venue: neutral ? "N" : "A", own: as, vs: hs });
    });
    for (const rows of byTeam.values()) rows.sort((a, b) => (a.date < b.date ? -1 : a.date > b.date ? 1 : a.gi - b.gi));
    return { byTeam, at, gameTeams, ids: payload.ids || null, dates: payload.dates, season: payload.season };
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
        sos: a.sosN ? r1(a.sos / a.sosN) : null, games: a.n,
        pace: a.paceN ? r1(a.pace / a.paceN) : r1(div(a.poss + a.oppPoss, 2 * a.n)),
        ppg: r1(o[S.pts] / a.n), rpg: r1(o[S.trb] / a.n), apg: r1(o[S.ast] / a.n),
        spg: r1(o[S.stl] / a.n), bpg: r1(o[S.blk] / a.n), tpg: r1(o[S.tov] / a.n),
        opp_ppg: r1(v[S.pts] / a.n), opp_rpg: r1(v[S.trb] / a.n), opp_apg: r1(v[S.ast] / a.n),
        opp_spg: r1(v[S.stl] / a.n), opp_bpg: r1(v[S.blk] / a.n), opp_tpg: r1(v[S.tov] / a.n),
        reb_100: r1(100 * div(o[S.trb], a.poss)), ast_100: r1(100 * div(o[S.ast], a.poss)),
        stl_100: r1(100 * div(o[S.stl], a.poss)), blk_100: r1(100 * div(o[S.blk], a.poss)),
        opp_reb_100: r1(100 * div(v[S.trb], a.oppPoss)), opp_ast_100: r1(100 * div(v[S.ast], a.oppPoss)),
        opp_stl_100: r1(100 * div(v[S.stl], a.oppPoss)), opp_blk_100: r1(100 * div(v[S.blk], a.oppPoss)),
        tpm_pg: r1(o[S.tpm] / a.n), opp_tpm_pg: r1(v[S.tpm] / a.n),
        tpm_100: r1(100 * div(o[S.tpm], a.poss)), opp_tpm_100: r1(100 * div(v[S.tpm], a.oppPoss)),
        pts_tot: o[S.pts], tpm_tot: o[S.tpm], reb_tot: o[S.trb], ast_tot: o[S.ast], stl_tot: o[S.stl], blk_tot: o[S.blk], tov_tot: o[S.tov],
        opp_pts_tot: v[S.pts], opp_tpm_tot: v[S.tpm], opp_reb_tot: v[S.trb], opp_ast_tot: v[S.ast],
        opp_stl_tot: v[S.stl], opp_blk_tot: v[S.blk], opp_tov_tot: v[S.tov],
        fg: r3(div(o[S.fgm], o[S.fga])), fg3: r3(div(o[S.tpm], o[S.tpa])), ft: r3(div(o[S.ftm], o[S.fta])),
        efg: r3(div(o[S.fgm] + 0.5 * o[S.tpm], o[S.fga])), ts: r3(div(o[S.pts], 2 * (o[S.fga] + 0.44 * o[S.fta]))),
        par3: r3(div(o[S.tpa], o[S.fga])), ftr: r3(div(o[S.fta], o[S.fga])),
        opp_efg: r3(div(v[S.fgm] + 0.5 * v[S.tpm], v[S.fga])), opp_fg3: r3(div(v[S.tpm], v[S.tpa])),
        opp_par3: r3(div(v[S.tpa], v[S.fga])), opp_ftr: r3(div(v[S.fta], v[S.fga])),
        d2: null, d3: null, opp_d2: null, opp_d3: null,   // shot distances: season files only
        tovp: r1(100 * div(o[S.tov], a.poss)), opp_tovp: r1(100 * div(v[S.tov], a.oppPoss)),
        orbp: r1(100 * div(o[S.orb], o[S.orb] + v[S.drb])), drbp: r1(100 * div(o[S.drb], o[S.drb] + v[S.orb])),
        astp: r1(100 * div(o[S.ast], o[S.fgm])), ast_to: r2(div(o[S.ast], o[S.tov])),
        ppp: r1(100 * div(o[S.pts], a.poss)), opp_ppp: r1(100 * div(v[S.pts], a.oppPoss)),
      });
    }
    rankBy(out, "net_eff", true); rankBy(out, "off_eff", true); rankBy(out, "def_eff", false);
    return out.sort((x, y) => (x.rank ?? 1e9) - (y.rank ?? 1e9));
  }

  // Team-game rows that passed the filter (games()) → one row per player per team.
  function players(ix, pp, teamRows, basePlayers, baseTeams) {
    const P = Object.fromEntries(pp.stats.map((s, i) => [s, i])), k = pp.stats.length, S = ix.at;

    // Team totals (sums of player lines) and opponent context, over the picked games.
    // Shooting Splits, from play-by-play counts. Same floors as build_shot_diet.py:
    // 20 tracked shots for the shares, 10 at a spot for its FG% or distance.
    const shooting = (s) => {
      const n = (key) => (P[key] == null ? 0 : s[P[key]]);
      const shots = n("rma") + n("mda") + n("tda"), makes = n("rmm") + n("mdm") + n("tdm");
      const share = (x) => (shots >= 20 ? r1(100 * x / shots) : null);
      const spot = (made, att) => (att >= 10 ? r3(made / att) : null);
      const dist = (sum, att) => (att >= 10 ? r1(sum / att / 10) : null);
      return {
        rimr: share(n("rma")), midr: share(n("mda")), thr3r: share(n("tda")),
        rimfg: spot(n("rmm"), n("rma")), midfg: spot(n("mdm"), n("mda")),
        astdp: makes > 0 ? r1(100 * n("asm") / makes) : null,
        d2: dist(n("d2s"), n("d2n")), d3: dist(n("d3s"), n("d3n")),
      };
    };
    const team = new Map(), ctx = new Map();
    const poss = (s) => s[S.fga] + 0.44 * s[S.fta] - s[S.orb] + s[S.tov];
    for (const r of teamRows) {
      let c = ctx.get(r.tid);
      if (!c) ctx.set(r.tid, c = { orb: 0, drb: 0, trb: 0, fga: 0, tpa: 0, poss: 0 });
      c.orb += r.vs[S.orb]; c.drb += r.vs[S.drb]; c.trb += r.vs[S.trb];
      c.fga += r.vs[S.fga]; c.tpa += r.vs[S.tpa]; c.poss += poss(r.vs);
    }
    const picked = new Set(teamRows.map((r) => `${r.gi}:${r.tid}`));   // team-game sides that passed
    const acc = new Map();
    for (const row of pp.rows) {
      const gi = row[0], side = row[1], id = row[2];
      const tid = ix.gameTeams[gi][side];
      if (!picked.has(`${gi}:${tid}`)) continue;
      let t = team.get(tid);
      if (!t) team.set(tid, t = { min: 0, fga: 0, fta: 0, tov: 0, fgm: 0, orb: 0, drb: 0, reb: 0 });
      for (const f of ["min", "fga", "fta", "tov", "fgm", "orb", "drb", "reb"]) t[f] += row[3 + P[f]];
      const key = `${id}:${tid}`;
      let a = acc.get(key);
      if (!a) acc.set(key, a = { id, tid, gp: 0, pmg: 0, s: new Array(k).fill(0) });
      a.gp++;
      for (let i = 0; i < k; i++) a.s[i] += row[3 + i] ?? 0;
      // +/- (live season): null where the game's stints are incomplete — those
      // games count toward neither the total nor the per-game average.
      if (P.pm != null && row[3 + P.pm] != null) a.pmg++;
    }

    const baseP = new Map(basePlayers.map((b) => [b.id, b]));
    const baseT = new Map(baseTeams.map((b) => [b.team_id, b]));
    const out = [], gs = [];
    for (const a of acc.values()) {
      const s = a.s, g = a.gp, t = team.get(a.tid), c = ctx.get(a.tid) || {};
      const b = baseP.get(a.id) || {}, bt = baseT.get(a.tid) || {};
      const m = s[P.min], fga = s[P.fga], fta = s[P.fta], tov = s[P.tov], pts = s[P.pts];
      const teamFull = t.min / 5;                               // team game-minutes
      const plays = fga + 0.44 * fta + tov, teamPlays = t.fga + 0.44 * t.fta + t.tov;
      const rate = (n, avail) => (m > 0 && avail > 0 ? 100 * n * teamFull / (m * avail) : null);
      const mateFgm = (m / teamFull) * t.fgm - s[P.fgm];
      const game = pts + 0.4 * s[P.fgm] - 0.7 * fga - 0.4 * (fta - s[P.ftm]) + 0.7 * s[P.orb] + 0.3 * s[P.drb]
                 + s[P.stl] + 0.7 * s[P.ast] + 0.7 * s[P.blk] - 0.4 * s[P.pf] - tov;
      const onPoss = t.min > 0 ? teamPlays * m / teamFull : 0;
      const gs100 = onPoss > 0 ? 100 * game / onPoss : null;
      if (gs100 != null && m > 0) gs.push([gs100, m]);
      out.push({
        id: a.id, n: b.n ?? String(a.id), tid: a.tid, t: bt.team ?? b.t, pos: b.pos, conf: bt.conf ?? b.conf,
        ht: b.ht, wt: b.wt, exp: b.exp, hw: b.hw, jn: b.jn,
        gp: g, mpg: r1(m / g), ppg: r1(pts / g), rpg: r1(s[P.reb] / g), apg: r1(s[P.ast] / g),
        spg: r1(s[P.stl] / g), bpg: r1(s[P.blk] / g), tpg: r1(tov / g),
        fg: r3(div(s[P.fgm], fga)), fg3: r3(div(s[P.tpm], s[P.tpa])), ft: r3(div(s[P.ftm], fta)),
        fg3m: r1(s[P.tpm] / g), fg3a: r1(s[P.tpa] / g), fg2m: r1((s[P.fgm] - s[P.tpm]) / g), fg2a: r1((fga - s[P.tpa]) / g),
        fgmpg: r1(s[P.fgm] / g), fgapg: r1(fga / g), ftmpg: r1(s[P.ftm] / g), ftapg: r1(fta / g),
        pts, tpm: s[P.tpm], reb: s[P.reb], ast: s[P.ast], stl: s[P.stl], blk: s[P.blk], tov, min: Math.round(m),
        efg: r3(div(s[P.fgm] + 0.5 * s[P.tpm], fga)), ts: r3(div(pts, 2 * (fga + 0.44 * fta))),
        par3: r3(div(s[P.tpa], fga)), ftr: r3(div(fta, fga)),
        usg: r1(m > 0 && teamPlays > 0 ? 100 * plays * teamFull / (m * teamPlays) : null),
        astp: r1(m > 0 && mateFgm > 0 ? 100 * s[P.ast] / mateFgm : null),
        tovp: r1(plays > 0 ? 100 * tov / plays : null),
        orbp: r1(rate(s[P.orb], t.orb + c.drb)), drbp: r1(rate(s[P.drb], t.drb + c.orb)),
        trbp: r1(rate(s[P.reb], t.reb + c.trb)), stlp: r1(rate(s[P.stl], c.poss)),
        blkp: r1(rate(s[P.blk], c.fga - c.tpa)),
        _gs100: gs100,
        advsrc: "season", on_off: null, resp: null, ...shooting(s),
        pm: a.pmg ? s[P.pm] : null, pm_pg: a.pmg ? r1(s[P.pm] / a.pmg) : null,
      });
    }
    // BPM proxy: Game Score per 100 team possessions, centered on the minutes-weighted average.
    const wsum = gs.reduce((x, [, w]) => x + w, 0);
    const avg = wsum ? gs.reduce((x, [v, w]) => x + v * w, 0) / wsum : 0;
    for (const r of out) { r.bpm = r._gs100 == null ? null : r1(r._gs100 - avg); delete r._gs100; }
    return out;
  }

  return { index, games, table, quad, players };
})();
if (typeof module !== "undefined") module.exports = SplitEngine;
