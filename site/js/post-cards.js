/* post-cards.js — 1080×1350 post graphics for the daily post kit (post-kit.html),
 * in the same look as js/game-graphic.js (whose drawing helpers it borrows).
 *
 *   PostCards.upset(canvas, u)     u = {day, provider, spread, beatBy, label, fav,
 *                                       teams: [{tid, name, abbr, rank, record, pts, top, shots, fg, won, dog}]}
 *   PostCards.slate(canvas, s)     s = {day, label, sub, rows: [{time, tv, away, home, neutral,
 *                                       favAbbr, favProb, spread, line, edge}]}  away/home = {tid, abbr, rank}
 *   PostCards.top25(canvas, t)     t = {day, label, sub, rows: [{rank, move, tid, name, conf, record, net}]}
 *   PostCards.leaders(canvas, d)   d = {day, season, label, title, sections: [{head, rows: [{rank, tid, name,
 *                                       conf, record | sub, value}]}]}   value = display text (make_leaders.py);
 *                                       sub replaces the "conf · record" line (players: team · pos · class)
 *
 * Every card: label + date across the top, MBB Stats logo + name bottom right.
 * Needs common.js (logoUrl), court.js, game-graphic.js.
 */
(function () {
  "use strict";
  const W = 1080, H = 1350, PAD = 60;
  const { loadImage, roundRect, fitFont, drawContain, Y_TOP } = GameGraphic.util;
  const C = { bg: "#F6F7FA", ink: "#111827", muted: "#4B5563", dim: "#6B7280", line: "#E2E6EE", card: "#FFFFFF",
              card2: "#F1F3F7", accent: "#E8590C", make: "#16A34A", miss: "#DC2626", good: "#16A34A", bad: "#DC2626" };
  const longDate = (d) => new Date(`${d}T12:00:00`).toLocaleDateString("en-US", { weekday: "short", month: "short", day: "numeric" });
  const fonts = () => Promise.all(["900 56px Inter", "800 40px Inter", "700 26px Inter", "600 26px Inter"].map((f) => document.fonts.load(f)));

  async function frame(canvas, label, day) {
    canvas.width = W; canvas.height = H;
    const ctx = canvas.getContext("2d");
    await fonts();
    ctx.fillStyle = C.bg; ctx.fillRect(0, 0, W, H);
    ctx.textBaseline = "alphabetic"; ctx.textAlign = "left";
    ctx.fillStyle = C.accent; ctx.font = "800 30px Inter";
    if (ctx.letterSpacing !== undefined) ctx.letterSpacing = "3px";
    ctx.fillText(label.toUpperCase(), PAD, PAD + 30);
    if (ctx.letterSpacing !== undefined) ctx.letterSpacing = "0px";
    if (day) {
      ctx.fillStyle = C.muted; ctx.font = "700 28px Inter"; ctx.textAlign = "right";
      ctx.fillText(longDate(day), W - PAD, PAD + 30); ctx.textAlign = "left";
    }
    return ctx;
  }

  async function footer(ctx) {
    const brand = await loadImage("img/logo.png");
    const fy = H - PAD + 6;
    ctx.textAlign = "right"; ctx.fillStyle = C.ink; ctx.font = "800 28px Inter";
    const handle = "MBB Stats";
    ctx.fillText(handle, W - PAD, fy);
    if (brand) drawContain(ctx, brand, W - PAD - ctx.measureText(handle).width - 56, fy - 36, 46);
    ctx.textAlign = "left";
  }

  const loadLogos = (ids) => Promise.all(ids.map((id) => loadImage(logoUrl(id)))).then((imgs) => new Map(ids.map((id, i) => [id, imgs[i]])));

  // A half court with makes/misses, size w at (x, y). shots = {mx, my, hx, hy} (court.js feet).
  function miniCourt(ctx, x, y, w, shots) {
    const scale = w / (X_RANGE[1] - X_RANGE[0]);
    const h = (Y_TOP - Y_RANGE[0]) * scale;
    const px = (v) => x + (v - X_RANGE[0]) * scale, py = (v) => y + (Y_TOP - v) * scale;
    roundRect(ctx, x, y, w, h, 16); ctx.save(); ctx.clip();
    ctx.fillStyle = C.card; ctx.fillRect(x, y, w, h);
    ctx.strokeStyle = "rgba(17,24,39,0.25)"; ctx.lineWidth = 2; ctx.lineJoin = "round"; ctx.lineCap = "round";
    for (const seg of courtTraces()) {
      ctx.beginPath();
      seg.x.forEach((v, i) => (i ? ctx.lineTo(px(v), py(seg.y[i])) : ctx.moveTo(px(v), py(seg.y[i]))));
      ctx.stroke();
    }
    const R = 6.5;
    for (let i = 0; i < shots.hx.length; i++) {
      const cx = px(shots.hx[i]), cy = py(shots.hy[i]);
      ctx.strokeStyle = C.miss; ctx.lineWidth = 3.5;
      ctx.beginPath(); ctx.moveTo(cx - R, cy - R); ctx.lineTo(cx + R, cy + R); ctx.moveTo(cx + R, cy - R); ctx.lineTo(cx - R, cy + R); ctx.stroke();
    }
    for (let i = 0; i < shots.mx.length; i++) {
      ctx.beginPath(); ctx.arc(px(shots.mx[i]), py(shots.my[i]), R + 1, 0, 2 * Math.PI);
      ctx.fillStyle = C.make; ctx.fill(); ctx.strokeStyle = "#FFFFFF"; ctx.lineWidth = 2; ctx.stroke();
    }
    ctx.restore();
    return h;
  }

  function chip(ctx, x, y, text, { fill = C.card, color = C.ink, icon = null, h = 56, size = 28 } = {}) {
    ctx.font = `800 ${size}px Inter`;
    const iw = icon ? h - 18 + 10 : 0;
    const w = ctx.measureText(text).width + 40 + iw;
    roundRect(ctx, x, y, w, h, h / 2); ctx.fillStyle = fill; ctx.fill();
    if (icon) drawContain(ctx, icon, x + 18, y + 9, h - 18);
    ctx.fillStyle = color; ctx.fillText(text, x + 20 + iw, y + h / 2 + size * 0.36);
    return w;
  }

  // ── upset ────────────────────────────────────────────────────────────────
  async function upset(canvas, u) {
    const ctx = await frame(canvas, u.label, u.day);
    const logos = await loadLogos(u.teams.map((t) => t.tid));
    const brand = await loadImage("img/logo.png");

    // Two team rows; the whole block sits a little above the middle of the card.
    const rowH = 150, courtW = (W - 2 * PAD - 24) / 2;
    const blockH = rowH * 2 + 26 + 56 + 34 + 54 + (Y_TOP - Y_RANGE[0]) * courtW / (X_RANGE[1] - X_RANGE[0]) + 36;
    const top = PAD + 70 + Math.max(0, (H - PAD - 60 - (PAD + 70) - blockH) * 0.4);
    roundRect(ctx, PAD, top, W - 2 * PAD, rowH * 2, 26); ctx.fillStyle = C.card; ctx.fill();
    ctx.fillStyle = C.line; ctx.fillRect(PAD + 30, top + rowH, W - 2 * PAD - 60, 2);
    u.teams.forEach((t, i) => {
      const y = top + rowH * i, mid = y + rowH / 2;
      const logo = logos.get(t.tid);
      if (logo) drawContain(ctx, logo, PAD + 30, mid - 48, 96);
      let x = PAD + 150;
      if (t.rank) {
        ctx.fillStyle = C.dim; ctx.font = "800 30px Inter"; ctx.fillText(String(t.rank), x, mid + 14);
        x += ctx.measureText(String(t.rank)).width + 14;
      }
      ctx.font = "900 50px Inter";
      ctx.fillStyle = t.won ? C.ink : C.dim;
      const scoreW = 200;
      const nameSize = fitFont(ctx, t.name, 900, 50, W - PAD - 30 - scoreW - x - 10);
      ctx.fillText(t.name, x, mid + nameSize * 0.18);
      ctx.fillStyle = C.muted; ctx.font = "700 26px Inter";
      ctx.fillText(t.record + (t.dog ? `   +${u.spread}` : ""), x, mid + 44);
      ctx.textAlign = "right"; ctx.font = "900 92px Inter"; ctx.fillStyle = t.won ? C.ink : C.dim;
      ctx.fillText(String(t.pts), W - PAD - 34, mid + 33); ctx.textAlign = "left";
    });

    // Line chips.
    const cy = top + rowH * 2 + 26;
    let cx = PAD;
    const model = u.provider === "model";
    cx += chip(ctx, cx, cy, `${u.fav} -${u.spread}` + (model ? "" : `  ·  ${u.provider ?? ""}`), { icon: model ? brand : null }) + 14;
    chip(ctx, cx, cy, `+${u.beatBy} vs spread`, { fill: "#FFF1E8", color: C.accent });

    // The two shot charts.
    const ty = cy + 56 + 34, gap = 24, w = (W - 2 * PAD - gap) / 2;
    u.teams.forEach((t, i) => {
      const x = PAD + i * (w + gap);
      const logo = logos.get(t.tid);
      if (logo) drawContain(ctx, logo, x, ty, 40);
      ctx.fillStyle = C.ink; ctx.font = "800 28px Inter"; ctx.fillText(t.abbr, x + 50, ty + 30);
      ctx.fillStyle = C.muted; ctx.font = "700 24px Inter"; ctx.textAlign = "right";
      ctx.fillText(t.fg, x + w, ty + 30); ctx.textAlign = "left";
      const h = miniCourt(ctx, x, ty + 54, w, t.shots);
      if (t.top) {
        ctx.fillStyle = C.muted; ctx.font = "700 24px Inter";
        fitFont(ctx, `${t.top[0]} ${t.top[1]}`, 700, 24, w);
        ctx.fillText(`${t.top[0]} ${t.top[1]}`, x, ty + 54 + h + 36);
      }
    });
    await footer(ctx);
  }

  // ── slate ────────────────────────────────────────────────────────────────
  async function slate(canvas, s) {
    const ctx = await frame(canvas, s.label, s.day);
    if (s.sub) { ctx.fillStyle = C.ink; ctx.font = "900 52px Inter"; ctx.fillText(s.sub, PAD, PAD + 100); }
    const logos = await loadLogos([...new Set(s.rows.flatMap((r) => [r.away.tid, r.home.tid]))]);
    const brand = await loadImage("img/logo.png");
    const top = PAD + (s.sub ? 140 : 70), avail = H - PAD - 70 - top;
    const n = s.rows.length, gap = 14, rowH = Math.min(150, (avail - gap * (n - 1)) / Math.max(n, 1));
    const y0 = top + Math.max(0, (avail - n * rowH - (n - 1) * gap) * 0.4);
    s.rows.forEach((r, i) => {
      const y = y0 + i * (rowH + gap);
      roundRect(ctx, PAD, y, W - 2 * PAD, rowH, 22); ctx.fillStyle = C.card; ctx.fill();
      const mid = y + rowH / 2, L = Math.min(64, rowH - 52);
      // time · tv
      ctx.fillStyle = C.dim; ctx.font = "700 22px Inter";
      ctx.fillText([r.time, r.tv].filter(Boolean).join("  ·  "), PAD + 26, y + 34);
      // teams
      let x = PAD + 26;
      const team = (t) => {
        const logo = logos.get(t.tid);
        if (logo) drawContain(ctx, logo, x, mid - L / 2 + 14, L);
        x += L + 12;
        if (t.rank) { ctx.fillStyle = C.dim; ctx.font = "800 22px Inter"; ctx.fillText(String(t.rank), x, mid + 24); x += ctx.measureText(String(t.rank)).width + 8; }
        ctx.fillStyle = C.ink; ctx.font = "900 36px Inter"; ctx.fillText(t.abbr, x, mid + 26); x += ctx.measureText(t.abbr).width + 18;
      };
      team(r.away);
      ctx.fillStyle = C.dim; ctx.font = "700 28px Inter"; const at = r.neutral ? "vs" : "@";
      ctx.fillText(at, x, mid + 24); x += ctx.measureText(at).width + 18;
      team(r.home);
      // right side: model pick, then line / edge
      const right = W - PAD - 26;
      ctx.textAlign = "right";
      if (r.favAbbr) {
        ctx.fillStyle = C.ink; ctx.font = "900 40px Inter";
        ctx.fillText(`${Math.round(r.favProb * 100)}%`, right, mid + 4);
        const sp = r.spread;
        ctx.font = "800 24px Inter"; ctx.fillStyle = C.muted;
        const txt = `${r.favAbbr} ${sp}`;
        ctx.fillText(txt, right, mid + 40);
        if (brand) drawContain(ctx, brand, right - ctx.measureText(txt).width - 34, mid + 18, 28);
      }
      if (r.line || r.edge) {
        ctx.font = "700 22px Inter"; ctx.fillStyle = r.edge ? C.accent : C.dim;
        ctx.fillText(r.edge ? `${r.line}  ·  ${r.edge}` : r.line, right, y + 34);
      }
      ctx.textAlign = "left";
    });
    await footer(ctx);
  }

  // ── top 25 ───────────────────────────────────────────────────────────────
  async function top25(canvas, t) {
    const ctx = await frame(canvas, t.label, t.day);
    if (t.sub) { ctx.fillStyle = C.ink; ctx.font = "900 52px Inter"; ctx.fillText(t.sub, PAD, PAD + 100); }
    const logos = await loadLogos(t.rows.map((r) => r.tid));
    const top = PAD + (t.sub ? 130 : 60), rowH = (H - PAD - 80 - top) / t.rows.length;
    roundRect(ctx, PAD, top, W - 2 * PAD, rowH * t.rows.length, 22); ctx.fillStyle = C.card; ctx.fill();
    t.rows.forEach((r, i) => {
      const y = top + i * rowH, mid = y + rowH / 2;
      if (i) { ctx.fillStyle = C.card2; ctx.fillRect(PAD + 20, y, W - 2 * PAD - 40, 2); }
      ctx.fillStyle = C.ink; ctx.font = "900 28px Inter"; ctx.textAlign = "right";
      ctx.fillText(String(r.rank), PAD + 66, mid + 10); ctx.textAlign = "left";
      if (r.move) {
        ctx.font = "800 18px Inter"; ctx.fillStyle = r.move > 0 ? C.good : C.bad;
        ctx.fillText(`${r.move > 0 ? "▲" : "▼"}${Math.abs(r.move)}`, PAD + 78, mid + 7);
      }
      const logo = logos.get(r.tid), L = rowH - 10;
      if (logo) drawContain(ctx, logo, PAD + 130, mid - L / 2, L);
      ctx.fillStyle = C.ink; const nameX = PAD + 130 + L + 14;
      fitFont(ctx, r.name, 800, 27, 470);
      ctx.fillText(r.name, nameX, mid + 10);
      ctx.fillStyle = C.dim; ctx.font = "700 20px Inter";
      ctx.fillText(r.conf ?? "", PAD + 690, mid + 8);
      ctx.fillStyle = C.muted; ctx.font = "700 22px Inter"; ctx.textAlign = "right";
      ctx.fillText(r.record ?? "", W - PAD - 130, mid + 8);
      ctx.fillStyle = r.net >= 0 ? C.ink : C.bad; ctx.font = "900 28px Inter";
      ctx.fillText((r.net >= 0 ? "+" : "−") + Math.abs(r.net).toFixed(1), W - PAD - 24, mid + 10);
      ctx.textAlign = "left";
    });
    await footer(ctx);
  }

  // ── stat leaders: a stat's highest and lowest teams (make_leaders.py) ─────
  // Sized for a phone feed, where the post shows at about a third of its size,
  // and kept inside the profile grid's centered 3:4 crop (~34px off each side).
  async function leaders(canvas, d) {
    const ctx = await frame(canvas, "", null);
    // Header: filter label (left) and date or season (right) on one line.
    const right = d.day ? longDate(d.day) : d.season || "";
    ctx.fillStyle = C.muted; ctx.font = "700 32px Inter"; ctx.textAlign = "right";
    ctx.fillText(right, W - PAD, PAD + 32);
    const rightW = ctx.measureText(right).width; ctx.textAlign = "left";
    if (d.label) {
      ctx.fillStyle = C.accent;
      if (ctx.letterSpacing !== undefined) ctx.letterSpacing = "3px";
      fitFont(ctx, d.label.toUpperCase(), 800, 32, W - 2 * PAD - rightW - 40);
      ctx.fillText(d.label.toUpperCase(), PAD, PAD + 32);
      if (ctx.letterSpacing !== undefined) ctx.letterSpacing = "0px";
    }
    ctx.fillStyle = C.ink; fitFont(ctx, d.title, 900, 88, W - 2 * PAD);
    ctx.fillText(d.title, PAD, PAD + 132);

    const logos = await loadLogos([...new Set(d.sections.flatMap((s) => s.rows.map((r) => r.tid)))]);
    const nRows = d.sections.reduce((n, s) => n + s.rows.length, 0);
    const headH = 56, gap = 22, top = PAD + 168, bottom = H - PAD - 62;
    const fixed = d.sections.length * headH + (d.sections.length - 1) * gap;
    const rowH = Math.min(120, (bottom - top - fixed) / Math.max(nRows, 1));
    let y = top + Math.max(0, (bottom - top - fixed - rowH * nRows) * 0.35);    // short lists sit mid-card
    const big = rowH >= 100;                                                  // fewer rows: larger type
    for (const sec of d.sections) {
      ctx.fillStyle = C.accent; ctx.font = "900 30px Inter";
      if (ctx.letterSpacing !== undefined) ctx.letterSpacing = "3px";
      ctx.fillText(sec.head.toUpperCase(), PAD + 4, y + 36);
      if (ctx.letterSpacing !== undefined) ctx.letterSpacing = "0px";
      y += headH;
      roundRect(ctx, PAD, y, W - 2 * PAD, rowH * sec.rows.length, 24); ctx.fillStyle = C.card; ctx.fill();
      sec.rows.forEach((r, i) => {
        const ry = y + i * rowH, mid = ry + rowH / 2;
        if (i) { ctx.fillStyle = C.card2; ctx.fillRect(PAD + 20, ry, W - 2 * PAD - 40, 2); }
        ctx.fillStyle = C.dim; ctx.font = `900 ${big ? 36 : 32}px Inter`; ctx.textAlign = "center";
        ctx.fillText(String(r.rank), PAD + 52, mid + 12); ctx.textAlign = "left";
        const logo = logos.get(r.tid), L = Math.min(rowH - 16, 96);
        if (logo) drawContain(ctx, logo, PAD + 98, mid - L / 2, L);
        const nameX = PAD + 98 + L + 18;
        ctx.fillStyle = C.ink; fitFont(ctx, r.name, 900, big ? 44 : 40, 500);
        ctx.fillText(r.name, nameX, mid + (big ? 2 : 0));
        ctx.fillStyle = C.muted; ctx.font = `700 ${big ? 29 : 26}px Inter`;
        ctx.fillText(r.sub ?? [r.conf, r.record].filter(Boolean).join("  ·  "), nameX, mid + (big ? 38 : 32));
        ctx.fillStyle = C.ink; ctx.font = `900 ${big ? 58 : 52}px Inter`; ctx.textAlign = "right";
        ctx.fillText(r.value, W - PAD - 28, mid + 19); ctx.textAlign = "left";
      });
      y += rowH * sec.rows.length + gap;
    }
    await footer(ctx);
  }

  window.PostCards = { upset, slate, top25, leaders, W, H };
})();
