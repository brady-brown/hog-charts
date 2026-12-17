/* resume.js — team résumés: quadrant and venue records, plus how far each game
 * moved the team's Net rating. Shared by Team Stats (Résumé columns) and the
 * team page.
 *
 *   Resume.build(games, ix, ranks, log)  → Map(team_id → résumé)
 *       games  team-game rows (SplitEngine.games)
 *       ranks  {team_id: rank} that sets the quadrants (NET, or site rank)
 *       log    splits/rating-log.json (hoglib/rating_log.py), optional
 *     résumé = { q: [[w,l] × 4], H: [w,l], A: [w,l], N: [w,l],
 *                games: [{gi, date, opp, venue, won, pts, oppPts, rank, quad, change}] }
 *       change = Net rating after that day's games − Net rating going in; null if unrated
 *   Resume.grade(opp, venue, ranks)      → {rank, quad}, for a game not yet played
 *   Resume.selectionSunday(season)       → "YYYY-MM-DD"; later games aren't résumé games
 *
 * Needs split-engine.js.
 */
const Resume = (() => {
  "use strict";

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

  function build(games, ix, ranks, log) {
    const PTS = ix.at.pts, out = new Map();
    for (const r of games) {
      let t = out.get(r.tid);
      if (!t) out.set(r.tid, t = { q: [[0, 0], [0, 0], [0, 0], [0, 0]], H: [0, 0], A: [0, 0], N: [0, 0], games: [] });
      const won = r.own[PTS] > r.vs[PTS], side = won ? 0 : 1;
      const { rank, quad } = grade(r.opp, r.venue, ranks || {});
      if (quad) t.q[quad - 1][side]++;
      t[r.venue][side]++;
      const net = log?.games?.[r.gi], k = ix.gameTeams[r.gi][0] === r.tid ? 0 : 2;   // home pair, then away pair
      const change = net && net[k] != null && net[k + 1] != null ? net[k + 1] - net[k] : null;
      t.games.push({ gi: r.gi, date: r.date, opp: r.opp, venue: r.venue, won,
                     pts: r.own[PTS], oppPts: r.vs[PTS], rank, quad, change });
    }
    return out;
  }

  return { build, grade, selectionSunday };
})();
if (typeof module !== "undefined") module.exports = { Resume };
