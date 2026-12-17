/* runs.js — scoring runs and droughts, from splits/runs.json (hoglib/runs.py,
 * which documents the layout). Shared by Team Stats (Runs columns) and the team page.
 *
 *   Runs.build(games, ix, log)  → Map(team_id → {n, made, allowed, games: [...]})
 *       games  team-game rows (SplitEngine.games); ix = their SplitEngine index
 *     n = games with usable play-by-play; made / allowed = runs of log.run_min+ points
 *     game = {gi, date, opp, venue, won, pts, oppPts, mine, theirs}
 *     mine / theirs = {runs, best, from, to, drought, droughtFrom}
 *   Runs.clock(elapsed)     → "1H 12:34" (time left in the half / overtime)
 *   Runs.minutes(seconds)   → "4:12"
 */
const Runs = (() => {
  "use strict";
  const HALF = 1200, OVERTIME = 300;

  const side = (row, at) => ({ runs: row[at], best: row[at + 1], from: row[at + 2], to: row[at + 3],
                               drought: row[at + 4], droughtFrom: row[at + 5] });

  function build(games, ix, log) {
    const PTS = ix.at.pts, out = new Map();
    for (const r of games) {
      const row = log?.games?.[r.gi];
      if (!row) continue;
      let t = out.get(r.tid);
      if (!t) out.set(r.tid, t = { n: 0, made: 0, allowed: 0, games: [] });
      const home = ix.gameTeams[r.gi][0] === r.tid;
      const mine = side(row, home ? 0 : 6), theirs = side(row, home ? 6 : 0);
      t.n++; t.made += mine.runs; t.allowed += theirs.runs;
      t.games.push({ gi: r.gi, date: r.date, opp: r.opp, venue: r.venue, won: r.own[PTS] > r.vs[PTS],
                     pts: r.own[PTS], oppPts: r.vs[PTS], mine, theirs });
    }
    return out;
  }

  const minutes = (s) => `${Math.floor(s / 60)}:${String(Math.round(s % 60)).padStart(2, "0")}`;

  function clock(elapsed) {
    if (elapsed <= 2 * HALF) {
      const second = elapsed > HALF;
      return `${second ? "2H" : "1H"} ${minutes((second ? 2 * HALF : HALF) - elapsed)}`;
    }
    const ot = Math.ceil((elapsed - 2 * HALF) / OVERTIME);
    return `${ot > 1 ? ot : ""}OT ${minutes(2 * HALF + ot * OVERTIME - elapsed)}`;
  }

  return { build, clock, minutes };
})();
if (typeof module !== "undefined") module.exports = { Runs };
