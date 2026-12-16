/* ════════════════════════════════════════════════════════════════════════
   lineup-engine.js — compute ANY on/off split in the browser.

   Consumes the per-team payload written by build_site.py (section 4b) from the
   parquet tables build_lineups.py emits:

     roster : [{id, n}]                        index-addressable
     games  : ESPN game ids this team played
     stride : ints per stints row (17; older payloads: 12, or 11 with no games)
     poss_scale : possessions are stored ×poss_scale as ints (100; older: 10)
     stints : flat ints, `stride` per row —
              [p0..p4, PF, Poss_Off×scale, PA, Poss_Def×scale, secs, scope_bits, game,
               AST, TOV, REB, STL, BLK]
              pN are roster indices of OUR five on the floor. Possessions are
              stored ×poss_scale as ints because 0.44·FTA makes them fractional. game
              indexes `games`; the box counts are ours, for combos().
              (Payloads written before games existed have 11 per row and no
              game; they still work for the named scopes.)
     shots  : flat ints, 2 per shot — [stint_index, code]
              code = zone_index×4 + made×2 + is_our_shot
              is_our_shot=0 means the OPPONENT took it, i.e. our defense was on
              the floor for it.

   Nothing here is precomputed: pick any set of players and get that filter's
   ratings and shot profile with no possession threshold. Scope (reg / post /
   conf / nonconf / all) is a bitmask over the same payload, so one file per
   team serves every toggle. In place of a scope name, every call also takes a
   custom game filter: gameFilter(ix, espnIds) → only stints from those games
   (the Custom scope: dates, last N, venue, quadrant via split-engine.js).

   The stints are the same ones that build the Lineup Stats combos, so a
   one-player split here equals that player's row on the 1-Man tab.
   ════════════════════════════════════════════════════════════════════════ */
const LineupEngine = (function () {
  "use strict";

  const SHOT_STRIDE = 2, N_ZONES = 14;

  // Scope bitfield — MUST match SCOPE_BIT in build_lineups.py.
  const SCOPE_MASK = { reg: 1, post: 2, conf: 4, nonconf: 8, all: 1 | 2 };

  /** Bitmask per stint for fast membership tests. Rosters run well under 32
      players in practice; beyond that fall back to a Set per stint. */
  function index(payload) {
    const stride = payload.stride || (payload.games ? 12 : 11);
    const n = payload.stints.length / stride;
    const masks = new Uint32Array(n);
    const wide = payload.roster.length > 31 ? [] : null;
    for (let s = 0; s < n; s++) {
      const o = s * stride;
      let m = 0;
      const set = wide ? new Set() : null;
      for (let k = 0; k < 5; k++) {
        const pi = payload.stints[o + k];
        if (wide) set.add(pi); else m |= (1 << pi);
      }
      if (wide) wide.push(set); else masks[s] = m;
    }
    return { n, masks, wide, payload, stride, scale: payload.poss_scale || 10 };
  }

  /** A custom scope: only stints from these ESPN game ids. Pass the result
      wherever a scope name goes. Old payloads (no games) match nothing. */
  function gameFilter(ix, espnIds) {
    const want = new Set(espnIds.map(String));
    return { games: Uint8Array.from(ix.payload.games || [], (g) => (want.has(String(g)) ? 1 : 0)) };
  }

  // Does stint s belong to `scope` (a scope name or a gameFilter result)?
  function _inScope(ix, s, scope) {
    const S = ix.payload.stints, o = s * ix.stride;
    if (scope && typeof scope === "object") return ix.stride >= 12 && !!scope.games[S[o + 11]];
    return !!(S[o + 10] & (SCOPE_MASK[scope] ?? SCOPE_MASK.all));
  }

  const _has = (ix, s, pi) => ix.wide ? ix.wide[s].has(pi) : !!(ix.masks[s] & (1 << pi));

  /** Minutes played per roster index, for ordering the player pool. */
  function minutes(ix, scope) {
    const S = ix.payload.stints;
    const out = new Array(ix.payload.roster.length).fill(0);
    for (let s = 0; s < ix.n; s++) {
      const o = s * ix.stride;
      if (!_inScope(ix, s, scope)) continue;
      const mins = S[o + 9] / 60;
      for (let k = 0; k < 5; k++) out[S[o + k]] += mins;
    }
    return out;
  }

  /** Stints where every player in `onIdxs` is ON the floor and every player in
      `offIdxs` is OFF it, within one scope — the two-bucket Builder filter. */
  function selectStints(ix, onIdxs, offIdxs, scope) {
    const out = [];
    for (let s = 0; s < ix.n; s++) {
      if (!_inScope(ix, s, scope)) continue;
      let ok = true;
      for (const pi of onIdxs) if (!_has(ix, s, pi)) { ok = false; break; }
      if (ok) for (const pi of offIdxs) if (_has(ix, s, pi)) { ok = false; break; }
      if (ok) out.push(s);
    }
    return out;
  }

  /** Ratings aggregated over a stint selection. Null when nothing matched at
      all; an individual rating is null when that end had no possessions, which
      a small enough filter can produce on one side only. */
  function agg(ix, sel) {
    const S = ix.payload.stints;
    let pf = 0, possFor = 0, pa = 0, possAgainst = 0, secs = 0;
    for (const s of sel) {
      const o = s * ix.stride;
      pf += S[o + 5]; possFor += S[o + 6]; pa += S[o + 7]; possAgainst += S[o + 8];
      secs += S[o + 9];
    }
    possFor /= ix.scale; possAgainst /= ix.scale;
    if (possFor <= 0 && possAgainst <= 0) return null;
    const mins = secs / 60;
    const ortg = possFor > 0 ? pf / possFor * 100 : null;
    const drtg = possAgainst > 0 ? pa / possAgainst * 100 : null;
    return {
      ortg, drtg,
      net: (ortg != null && drtg != null) ? ortg - drtg : null,
      poss: (possFor + possAgainst) / 2, mins,
      pace: mins > 0 ? ((possFor + possAgainst) / 2) / mins * 40 : null,
      stints: sel.length,
    };
  }

  /** Shot profile by zone over a stint selection.
      side "own" = shots we took; "opp" = shots the opponent took against us.
      Returns [[zone_index, makes, attempts], …] — the shape ZoneChart wants. */
  function zoneProfile(ix, sel, side) {
    const want = side === "own" ? 1 : 0;
    const inSelection = new Uint8Array(ix.n);
    for (const s of sel) inSelection[s] = 1;
    const made = new Array(N_ZONES).fill(0), att = new Array(N_ZONES).fill(0);
    const H = ix.payload.shots;
    for (let i = 0; i < H.length; i += SHOT_STRIDE) {
      if (!inSelection[H[i]]) continue;
      const code = H[i + 1];
      if ((code & 1) !== want) continue;
      const z = code >> 2;
      att[z]++; if ((code >> 1) & 1) made[z]++;
    }
    const out = [];
    for (let z = 0; z < N_ZONES; z++) if (att[z] > 0) out.push([z, made[z], att[z]]);
    return out;
  }

  /** Zone totals collapsed into readable buckets for the summary table. */
  const BUCKETS = [
    ["Rim", [0]],
    ["Close mid", [1, 2, 3]],
    ["Mid", [4, 5, 6, 7, 8]],
    ["Corner 3", [9, 13]],
    ["Above the break 3", [10, 11, 12]],
  ];
  function buckets(zoneData) {
    const byZone = {};
    for (const [z, m, a] of zoneData) byZone[z] = { m, a };
    return BUCKETS.map(([label, zones]) => {
      let made = 0, att = 0;
      zones.forEach(z => { const v = byZone[z]; if (v) { made += v.m; att += v.a; } });
      return { label, made, att, pct: att ? made / att : null };
    });
  }

  /** Lineup Stats rows for one scope: every `size`-man combination (1, 2, 3 or
      5) of the five-man units in it, rolled up exactly as build_lineups.py's
      compute_combo_stats does — sum the units, then rate. Names are sorted
      alphabetically inside a combo, as there. Box rates are null on payloads
      without box counts. */
  function combos(ix, size, scope) {
    const S = ix.payload.stints, st = ix.stride, R = ix.payload.roster, hasBox = st >= 17;
    // 1. five-man units in scope
    const units = new Map();
    for (let s = 0; s < ix.n; s++) {
      if (!_inScope(ix, s, scope)) continue;
      const o = s * st;
      const five = [S[o], S[o + 1], S[o + 2], S[o + 3], S[o + 4]].map((i) => R[i].n).sort();
      const key = five.join("\u0001");
      let u = units.get(key);
      if (!u) units.set(key, u = { five, v: new Float64Array(10) });
      const v = u.v;
      v[0] += S[o + 5]; v[1] += S[o + 6]; v[2] += S[o + 7]; v[3] += S[o + 8]; v[4] += S[o + 9];
      if (hasBox) for (let k = 0; k < 5; k++) v[5 + k] += S[o + 12 + k];
    }
    // 2. every size-man subset of each unit
    const acc = new Map();
    const pick = (arr, k, start, cur, out) => {
      if (cur.length === k) { out.push(cur.slice()); return; }
      for (let i = start; i < arr.length; i++) { cur.push(arr[i]); pick(arr, k, i + 1, cur, out); cur.pop(); }
    };
    for (const u of units.values()) {
      const subs = []; pick(u.five, +size, 0, [], subs);
      for (const c of subs) {
        const key = c.join(", ");
        let a = acc.get(key);
        if (!a) acc.set(key, a = new Float64Array(10));
        for (let k = 0; k < 10; k++) a[k] += u.v[k];
      }
    }
    // 3. rate
    const r1 = (x) => (x == null || !isFinite(x) ? null : Math.round(x * 10) / 10);
    const r2 = (x) => (x == null || !isFinite(x) ? null : Math.round(x * 100) / 100);
    const out = [];
    for (const [Combo, a] of acc) {
      const pf = a[0], possOff = a[1] / ix.scale, pa = a[2];
      const possDef = a[3] > 0 ? a[3] / ix.scale : possOff;        // fall back as build_lineups does
      const ortg = possOff > 0 ? pf / possOff * 100 : null, drtg = possDef > 0 ? pa / possDef * 100 : null;
      const per100 = (x) => (hasBox && possOff > 0 ? r2(x / possOff * 100) : null);
      out.push({
        Combo, Mins: r1(a[4] / 60), Avg_Poss: r1((possOff + possDef) / 2),
        NetRtg: r2((ortg ?? 0) - (drtg ?? 0)), ORtg: r1(ortg), DRtg: r1(drtg),
        AST_100: per100(a[5]), TOV_100: per100(a[6]), REB_100: per100(a[7]),
        STL_100: per100(a[8]), BLK_100: per100(a[9]),
      });
    }
    return out;
  }

  /** The headline call: ratings + both shot profiles for one filter. */
  function filter(ix, onIdxs, offIdxs, scope) {
    const sel = selectStints(ix, onIdxs, offIdxs, scope);
    return {
      ratings:  agg(ix, sel),
      ownZones: zoneProfile(ix, sel, "own"),
      oppZones: zoneProfile(ix, sel, "opp"),
      stints:   sel.length,
    };
  }

  return { index, filter, minutes, selectStints, agg, zoneProfile, buckets,
           gameFilter, combos, BUCKETS, SCOPE_MASK };
})();
