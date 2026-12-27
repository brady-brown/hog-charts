/* resume.js — team résumés: quadrant and venue records, plus wins above bubble
 * (WAB) per game. Shared by Team Stats (Résumé columns) and the team page.
 *
 *   Resume.bubble(predictor)              → WAB context from data/{season}/predictor.json, or null
 *   Resume.build(games, ix, ranks, wab)   → Map(team_id → résumé)
 *       games  team-game rows (SplitEngine.games)
 *       ranks  {team_id: rank} that sets the quadrants (NET, or site rank)
 *       wab    Resume.bubble(...) result, optional (no WAB without it)
 *     résumé = { q: [[w,l] × 4], H: [w,l], A: [w,l], N: [w,l], wab: total|null,
 *                games: [{gi, date, opp, venue, won, pts, oppPts, rank, quad, wab}] }
 *   Resume.grade(opp, venue, ranks)       → {rank, quad}, for a game not yet played
 *   Resume.selectionSunday(season)        → "YYYY-MM-DD"; later games aren't résumé games
 *
 * WAB: a bubble team — the BUBBLE_RANK-th best team in the predictor's ratings —
 * plays the same game (same opponent, same venue). A win is worth 1 − its chance
 * of winning, a loss −(its chance); a team's WAB is the sum over its games.
 * Both sides are rated at their current level with recent form left out (form 0),
 * as the quadrants rate opponents at their current rank.
 *
 * Needs split-engine.js and predict.js (predictGame) for WAB.
 */
const Resume = (() => {
  "use strict";

  const BUBBLE_RANK = 45;

  // Always the Sunday that falls on March 12–18.
  function selectionSunday(season) {
    const d = new Date(Date.UTC(season, 2, 12));
    d.setUTCDate(12 + ((7 - d.getUTCDay()) % 7));
    return d.toISOString().slice(0, 10);
  }

  function grade(opp, venue, ranks) {
    const rank = ranks[opp] ?? null;
    return { rank, quad: SplitEngine.quad(rank, venue) };
  }

  function bubble(predictor) {
    const model = predictor?.model, teams = (predictor?.teams ?? []).filter((t) => t.net_eff != null);
    if (!model || teams.length < BUBBLE_RANK || typeof predictGame !== "function") return null;
    const ref = [...teams].sort((a, b) => b.net_eff - a.net_eff)[BUBBLE_RANK - 1];
    const adv = teams.map((t) => t.home_adv).filter((v) => v != null).sort((a, b) => a - b);
    return {
      model,
      team: { net_eff: ref.net_eff, pace: model.league_avg_pace, form: 0,
              home_adv: adv.length ? adv[adv.length >> 1] : undefined },   // a typical home edge
      byId: new Map(teams.map((t) => [t.team_id, { ...t, form: 0 }])),
    };
  }

  // The bubble team's chance to win this game; venue is from the résumé team's side.
  function bubbleWinProb(ctx, opp, venue) {
    const o = ctx?.byId.get(opp);
    if (!o) return null;
    return predictGame(ctx.model, ctx.team, o, venue === "H" ? "home1" : venue === "A" ? "home2" : "neutral").prob;
  }

  function build(games, ix, ranks, wab) {
    const PTS = ix.at.pts, out = new Map();
    for (const r of games) {
      let t = out.get(r.tid);
      if (!t) out.set(r.tid, t = { q: [[0, 0], [0, 0], [0, 0], [0, 0]], H: [0, 0], A: [0, 0], N: [0, 0],
                                   wab: wab ? 0 : null, games: [] });
      const won = r.own[PTS] > r.vs[PTS], side = won ? 0 : 1;
      const { rank, quad } = grade(r.opp, r.venue, ranks || {});
      if (quad) t.q[quad - 1][side]++;
      t[r.venue][side]++;
      const p = wab ? bubbleWinProb(wab, r.opp, r.venue) : null;
      const value = p == null ? null : (won ? 1 : 0) - p;
      if (value != null) t.wab += value;
      t.games.push({ gi: r.gi, date: r.date, opp: r.opp, venue: r.venue, won,
                     pts: r.own[PTS], oppPts: r.vs[PTS], rank, quad, wab: value });
    }
    return out;
  }

  return { build, bubble, grade, selectionSunday, BUBBLE_RANK };
})();
if (typeof module !== "undefined") module.exports = { Resume };
