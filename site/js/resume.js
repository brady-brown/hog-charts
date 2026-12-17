/* resume.js — team résumés: quadrant records, venue records and wins above
 * bubble (WAB). Shared by Team Stats (Résumé columns) and the team page.
 *
 *   Resume.build(games, ix, baseRows, ranks)  → Map(team_id → résumé)
 *       games     team-game rows (SplitEngine.games)
 *       baseRows  team-stats-all.json rows (full-season net_eff)
 *       ranks     {team_id: rank} that sets the quadrants (NET, or site rank)
 *     résumé = { wab, wabRank, q: [[w,l] × 4], H: [w,l], A: [w,l], N: [w,l],
 *                games: [{gi, date, opp, venue, won, pts, oppPts, rank, quad, p, wab}] }
 *   Resume.grade(opp, venue, ctx)       → {rank, quad, p} for a game not yet played
 *   Resume.context(baseRows, ranks)     → ctx for grade()
 *   Resume.selectionSunday(season)      → "YYYY-MM-DD"; later games aren't résumé games
 *
 * WAB: for each game, p = the chance a bubble team would win it (same opponent,
 * same site). A win adds 1 − p, a loss subtracts p. The bubble team's rating is
 * the average of the teams ranked 40th–50th.
 *
 * p = logistic(NET_COEF × rating gap ± HOME_COEF), fit on every D-I game
 * 2021–2026 against full-season ratings; predicted and actual win rates agree
 * within about 1 point in every 10%-wide band.
 *
 * Needs split-engine.js.
 */
const Resume = (() => {
  "use strict";
  const NET_COEF = 0.114, HOME_COEF = 0.486;
  const BUBBLE_FROM = 40, BUBBLE_TO = 50;

  // Always the Sunday that falls on March 12–18.
  function selectionSunday(season) {
    const d = new Date(Date.UTC(season, 2, 12));
    d.setUTCDate(12 + ((7 - d.getUTCDay()) % 7));
    return d.toISOString().slice(0, 10);
  }

  function context(baseRows, ranks) {
    const net = new Map(baseRows.filter((r) => r.net_eff != null).map((r) => [r.team_id, r.net_eff]));
    const order = [...net.values()].sort((a, b) => b - a);
    const bubble = order.slice(BUBBLE_FROM - 1, BUBBLE_TO);
    return { net, ranks: ranks || {}, bubble: bubble.reduce((s, v) => s + v, 0) / (bubble.length || 1) };
  }

  function grade(opp, venue, ctx) {
    const rank = ctx.ranks[opp] ?? null, rating = ctx.net.get(opp);
    const edge = venue === "H" ? HOME_COEF : venue === "A" ? -HOME_COEF : 0;
    const p = rating == null ? null : 1 / (1 + Math.exp(-(NET_COEF * (ctx.bubble - rating) + edge)));
    return { rank, quad: SplitEngine.quad(rank, venue), p };
  }

  function build(games, ix, baseRows, ranks) {
    const ctx = context(baseRows, ranks), PTS = ix.at.pts, out = new Map();
    for (const r of games) {
      let t = out.get(r.tid);
      if (!t) out.set(r.tid, t = { wab: 0, wabRank: null, q: [[0, 0], [0, 0], [0, 0], [0, 0]],
                                   H: [0, 0], A: [0, 0], N: [0, 0], games: [] });
      const won = r.own[PTS] > r.vs[PTS], side = won ? 0 : 1;
      const { rank, quad, p } = grade(r.opp, r.venue, ctx);
      const wab = p == null ? null : won ? 1 - p : -p;
      if (quad) t.q[quad - 1][side]++;
      t[r.venue][side]++;
      if (wab != null) t.wab += wab;
      t.games.push({ gi: r.gi, date: r.date, opp: r.opp, venue: r.venue, won,
                     pts: r.own[PTS], oppPts: r.vs[PTS], rank, quad, p, wab });
    }
    const wabs = [...out.values()].map((t) => t.wab).sort((a, b) => b - a);
    for (const t of out.values()) t.wabRank = wabs.indexOf(t.wab) + 1;
    return out;
  }

  return { build, grade, context, selectionSunday };
})();
if (typeof module !== "undefined") module.exports = { Resume };
