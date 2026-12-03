/* Drawing and data helpers shared by the Module 4 and 5 labs. */
(function () {
  'use strict';
  const Lab = window.Lab;

  /* x-y chart drawn into part of an existing canvas */
  Lab.plotXY = function (ctx, box, cfg, col) {
    const { x, y, w, h } = box, L = 40, R = 8, T = 18, B = 24, pw = w - L - R, ph = h - T - B;
    const xr = cfg.xr || [0, 1], yr = cfg.yr || [0, 1];
    const X = (v) => x + L + ((v - xr[0]) / (xr[1] - xr[0] || 1)) * pw, Y = (v) => y + T + ph - ((Math.max(yr[0], Math.min(yr[1], v)) - yr[0]) / (yr[1] - yr[0] || 1)) * ph;
    ctx.save();
    ctx.font = '10.5px "IBM Plex Mono", monospace'; ctx.fillStyle = col.muted; ctx.strokeStyle = col.grid; ctx.lineWidth = 1;
    for (let t = 0; t <= 4; t++) {
      const vy = yr[0] + ((yr[1] - yr[0]) * t) / 4, yy = Math.round(Y(vy)) + 0.5;
      ctx.beginPath(); ctx.moveTo(x + L, yy); ctx.lineTo(x + L + pw, yy); ctx.stroke(); ctx.textAlign = 'right'; ctx.fillText(cfg.yfmt ? cfg.yfmt(vy) : Lab.fmt(vy, 2), x + L - 4, yy + 3);
    }
    const xt = cfg.xticks || [0, 1, 2, 3, 4].map((t) => xr[0] + ((xr[1] - xr[0]) * t) / 4);
    ctx.textAlign = 'center';
    xt.forEach((v) => ctx.fillText(cfg.xfmt ? cfg.xfmt(v) : Lab.fmt(v, 1), X(v), y + h - 8));
    ctx.textAlign = 'left';
    if (cfg.ylabel) ctx.fillText('↑ ' + cfg.ylabel, x + L + 2, y + 10);
    if (cfg.xlabel) { ctx.textAlign = 'right'; ctx.fillText(cfg.xlabel + ' →', x + L + pw, y + T + ph - 4); ctx.textAlign = 'left'; }
    if (cfg.marker !== undefined) { ctx.strokeStyle = col.muted; ctx.setLineDash([3, 3]); ctx.beginPath(); ctx.moveTo(X(cfg.marker), y + T); ctx.lineTo(X(cfg.marker), y + T + ph); ctx.stroke(); ctx.setLineDash([]); }
    cfg.series.forEach((s) => {
      const c = col[s.color] || s.color; ctx.strokeStyle = c; ctx.fillStyle = c; ctx.lineWidth = s.width || 2.2; ctx.setLineDash(s.dash || []);
      ctx.beginPath(); let st = false;
      s.points.forEach((p) => { if (!isFinite(p[1])) { st = false; return; } if (!st) { ctx.moveTo(X(p[0]), Y(p[1])); st = true; } else ctx.lineTo(X(p[0]), Y(p[1])); });
      ctx.stroke(); ctx.setLineDash([]);
      if (s.dots) s.points.forEach((p) => { if (isFinite(p[1])) { ctx.beginPath(); ctx.arc(X(p[0]), Y(p[1]), 3, 0, 7); ctx.fill(); } });
    });
    if (cfg.legend !== false) {
      let lx = x + L + 6; const ly = y + T + 4;
      cfg.series.filter((s) => s.label).forEach((s) => { const c = col[s.color] || s.color; ctx.fillStyle = c; ctx.fillRect(lx, ly, 12, 3); ctx.fillStyle = col.ink; ctx.fillText(s.label, lx + 16, ly + 5); lx += 24 + ctx.measureText(s.label).width; });
    }
    ctx.restore();
    return { X, Y };
  };

  /* bar chart of named values into a box */
  Lab.barsXY = function (ctx, box, items, col, opt) {
    opt = opt || {};
    const { x, y, w, h } = box, n = items.length, gap = 4, bw = (w - 10) / n - gap, max = opt.max || Math.max(1e-9, ...items.map((it) => Math.max(...it.values)));
    ctx.save(); ctx.font = '11px "IBM Plex Sans", sans-serif'; ctx.textAlign = 'center';
    items.forEach((it, i) => {
      const x0 = x + 5 + i * (bw + gap), k = it.values.length, sw = bw / k;
      it.values.forEach((v, j) => { const hh = (Math.max(0, v) / max) * (h - 34); ctx.fillStyle = col[(opt.colors || ['accent', 'c1', 'c2'])[j]] || col.accent; ctx.fillRect(x0 + j * sw, y + h - 22 - hh, Math.max(1, sw - 1), hh); });
      ctx.fillStyle = col.ink; ctx.save(); ctx.translate(x0 + bw / 2, y + h - 8); if (bw < 34) { ctx.rotate(-0.6); ctx.textAlign = 'right'; } ctx.fillText(it.label, 0, 0); ctx.restore();
    });
    ctx.restore();
  };

  /* ---------- pictures ---------- */
  const cv = document.createElement('canvas'), cx = cv.getContext('2d', { willReadFrequently: true });
  function grab(S, size) {
    const px = cx.getImageData(0, 0, S, S).data, f = S / size, t = { c: 3, h: size, w: size, d: new Float32Array(3 * size * size) }, n = size * size;
    for (let y = 0; y < size; y++) for (let x = 0; x < size; x++) for (let c = 0; c < 3; c++) {
      let s = 0, cnt = 0;
      for (let dy = 0; dy < f; dy++) for (let dx = 0; dx < f; dx++) { s += px[(Math.floor(y * f + dy) * S + Math.floor(x * f + dx)) * 4 + c]; cnt++; }
      t.d[c * n + y * size + x] = s / cnt / 255;
    }
    return t;
  }
  /* procedural colour pictures, drawn at 128 px and averaged down to `size` */
  Lab.makePicture = function (kind, size, r) {
    const S = 128; cv.width = S; cv.height = S; cx.setTransform(1, 0, 0, 1, 0, 0);
    r = r || Lab.rng(1);
    if (kind === 'scene') {
      const g = cx.createLinearGradient(0, 0, 0, 80); g.addColorStop(0, '#4f8fd8'); g.addColorStop(1, '#b9dcf5'); cx.fillStyle = g; cx.fillRect(0, 0, S, S);
      cx.fillStyle = '#ffd34d'; cx.beginPath(); cx.arc(96, 26, 13, 0, 7); cx.fill();
      cx.fillStyle = '#5fa65a'; cx.beginPath(); cx.moveTo(0, 86); cx.quadraticCurveTo(40, 58, 76, 84); cx.quadraticCurveTo(104, 70, 128, 80); cx.lineTo(128, 128); cx.lineTo(0, 128); cx.fill();
      cx.fillStyle = '#3d7d3a'; cx.fillRect(0, 100, S, 28);
      cx.fillStyle = '#e8e0cf'; cx.fillRect(22, 74, 34, 28); cx.fillStyle = '#b5452c'; cx.beginPath(); cx.moveTo(17, 76); cx.lineTo(39, 56); cx.lineTo(61, 76); cx.fill();
      cx.fillStyle = '#6b4226'; cx.fillRect(34, 86, 9, 16); cx.fillStyle = '#7fb6e0'; cx.fillRect(25, 80, 7, 7); cx.fillRect(46, 80, 7, 7);
      cx.fillStyle = '#7a5230'; cx.fillRect(92, 74, 6, 28); cx.fillStyle = '#2f6f35'; cx.beginPath(); cx.arc(95, 68, 14, 0, 7); cx.fill();
      cx.fillStyle = '#fff'; [[30, 22], [44, 18], [56, 24]].forEach(([a, b]) => { cx.beginPath(); cx.arc(a, b, 8, 0, 7); cx.fill(); });
    } else if (kind === 'smiley') {
      cx.fillStyle = '#1b1b1b'; cx.fillRect(0, 0, S, S); cx.fillStyle = '#f2c94c'; cx.beginPath(); cx.arc(64, 64, 50, 0, 7); cx.fill();
      cx.fillStyle = '#1b1b1b'; cx.beginPath(); cx.arc(46, 52, 7, 0, 7); cx.arc(82, 52, 7, 0, 7); cx.fill();
      cx.strokeStyle = '#1b1b1b'; cx.lineWidth = 7; cx.beginPath(); cx.arc(64, 66, 28, 0.15 * Math.PI, 0.85 * Math.PI); cx.stroke();
    } else if (kind === 'digit') {
      cx.fillStyle = '#000'; cx.fillRect(0, 0, S, S); cx.fillStyle = '#fff'; cx.font = 'bold 104px sans-serif'; cx.textAlign = 'center'; cx.textBaseline = 'middle'; cx.fillText('7', 64, 70);
    } else if (kind === 'rainbow') {
      const g = cx.createLinearGradient(0, 0, S, 0); ['#ff0000', '#ffff00', '#00ff00', '#00ffff', '#0000ff', '#ff00ff'].forEach((c, i) => g.addColorStop(i / 5, c)); cx.fillStyle = g; cx.fillRect(0, 0, S, S);
      const v = cx.createLinearGradient(0, 0, 0, S); v.addColorStop(0, 'rgba(255,255,255,0)'); v.addColorStop(1, 'rgba(0,0,0,1)'); cx.fillStyle = v; cx.fillRect(0, 0, S, S);
    } else if (kind === 'shapes') {
      cx.fillStyle = '#111'; cx.fillRect(0, 0, S, S); cx.fillStyle = '#fff';
      Lab.drawShape(cx, 'square', 36, 38, 20, 0); Lab.drawShape(cx, 'circle', 92, 40, 21, 0); Lab.drawShape(cx, 'triangle', 38, 94, 24, 0); Lab.drawShape(cx, 'cross', 92, 94, 22, 0.3);
    } else if (kind === 'checker') {
      for (let i = 0; i < 8; i++) for (let j = 0; j < 8; j++) { cx.fillStyle = (i + j) % 2 ? '#fff' : '#000'; cx.fillRect(i * 16, j * 16, 16, 16); }
    } else if (kind === 'blank') { cx.fillStyle = '#000'; cx.fillRect(0, 0, S, S); }
    return grab(S, size);
  };
  Lab.toGray = function (t) {
    if (t.c === 1) return t;
    const n = t.h * t.w, o = { c: 1, h: t.h, w: t.w, d: new Float32Array(n) };
    for (let i = 0; i < n; i++) o.d[i] = 0.299 * t.d[i] + 0.587 * t.d[n + i] + 0.114 * t.d[2 * n + i];
    return o;
  };
  /* one 2D convolution with a k×k kernel, zero padding, optional stride; returns { h, w, d } */
  Lab.conv2d = function (g, K, k, stride, pad) {
    stride = stride || 1; pad = pad === undefined ? (k - 1) >> 1 : pad;
    const oh = Math.floor((g.h + 2 * pad - k) / stride) + 1, ow = Math.floor((g.w + 2 * pad - k) / stride) + 1, d = new Float32Array(oh * ow);
    for (let y = 0; y < oh; y++) for (let x = 0; x < ow; x++) {
      let s = 0;
      for (let ky = 0; ky < k; ky++) for (let kx = 0; kx < k; kx++) { const iy = y * stride + ky - pad, ix = x * stride + kx - pad; if (iy >= 0 && iy < g.h && ix >= 0 && ix < g.w) s += K[ky * k + kx] * g.d[iy * g.w + ix]; }
      d[y * ow + x] = s;
    }
    return { h: oh, w: ow, d };
  };
  /* soft round brush on a size×size grey image (drawing pads) */
  Lab.paint = function (img, size, px, py, radius, value) {
    for (let y = Math.floor(py - radius - 1); y <= py + radius + 1; y++) for (let x = Math.floor(px - radius - 1); x <= px + radius + 1; x++) {
      if (x < 0 || y < 0 || x >= size || y >= size) continue;
      const d = Math.hypot(x + 0.5 - px, y + 0.5 - py), a = Math.max(0, Math.min(1, radius + 0.5 - d));
      const i = y * size + x; img[i] = value > 0 ? Math.max(img[i], a * value) : img[i] * (1 - a);
    }
  };
  /* draw a grey/colour cell grid with optional numbers */
  Lab.drawCells = function (ctx, vals, w, h, x0, y0, cell, col, opt) {
    opt = opt || {};
    const lo = opt.lo !== undefined ? opt.lo : Math.min(...vals), hi = opt.hi !== undefined ? opt.hi : Math.max(...vals);
    ctx.save(); ctx.font = `${Math.max(8, Math.min(14, cell * 0.36))}px "IBM Plex Mono", monospace`; ctx.textAlign = 'center'; ctx.textBaseline = 'middle';
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
      const v = vals[y * w + x], t = hi > lo ? (v - lo) / (hi - lo) : 0;
      if (opt.signed) { const m = Math.max(Math.abs(lo), Math.abs(hi)) || 1, a = Math.min(1, Math.abs(v) / m), c = Lab.hexRgb(v >= 0 ? col.accent : col.c1), b = Lab.hexRgb(col.plot); ctx.fillStyle = `rgb(${b.map((u, i) => Math.round(u + (c[i] - u) * a)).join(',')})`; }
      else if (opt.tint) { const c = Lab.hexRgb(col.accent), b = Lab.hexRgb(col.plot), a = 0.06 + 0.9 * t; ctx.fillStyle = `rgb(${b.map((u, i) => Math.round(u + (c[i] - u) * a)).join(',')})`; }
      else { const g = Math.round(255 * t); ctx.fillStyle = `rgb(${g},${g},${g})`; }
      ctx.fillRect(x0 + x * cell, y0 + y * cell, cell, cell);
      if (opt.numbers && cell >= 18) { ctx.fillStyle = opt.signed ? col.ink : opt.tint ? (t > 0.6 ? '#fff' : col.ink) : t > 0.55 ? '#000' : '#fff'; ctx.fillText(opt.fmt ? opt.fmt(v) : String(Math.round(v)), x0 + (x + 0.5) * cell, y0 + (y + 0.5) * cell + 0.5); }
    }
    if (opt.grid !== false && cell >= 6) { ctx.strokeStyle = col.grid; ctx.lineWidth = 1; ctx.globalAlpha = 0.6; ctx.beginPath(); for (let i = 0; i <= w; i++) { ctx.moveTo(x0 + i * cell + 0.5, y0); ctx.lineTo(x0 + i * cell + 0.5, y0 + h * cell); } for (let j = 0; j <= h; j++) { ctx.moveTo(x0, y0 + j * cell + 0.5); ctx.lineTo(x0 + w * cell, y0 + j * cell + 0.5); } ctx.stroke(); }
    ctx.restore();
  };
  /* write tokens as wrapped chips on a canvas; returns their boxes */
  Lab.chips = function (ctx, toks, x0, y0, w, col, opt) {
    opt = opt || {};
    const fs = opt.size || 14, lh = fs + 12; let x = x0, y = y0; const boxes = [];
    ctx.save(); ctx.font = `${fs}px "IBM Plex Mono", monospace`; ctx.textBaseline = 'middle';
    toks.forEach((t, i) => {
      if (t.text === '\n') { x = x0; y += lh; return; }
      const tw = ctx.measureText(t.text).width + 8;
      if (x + tw > x0 + w && x > x0) { x = x0; y += lh; }
      ctx.fillStyle = t.bg || col.sunk || col.grid; ctx.beginPath(); if (ctx.roundRect) ctx.roundRect(x, y, tw, lh - 4, 4); else ctx.rect(x, y, tw, lh - 4); ctx.fill();
      if (t.ring) { ctx.strokeStyle = t.ring; ctx.lineWidth = 2; ctx.stroke(); }
      ctx.fillStyle = t.color || col.ink; ctx.fillText(t.text, x + 4, y + (lh - 4) / 2 + 1);
      if (t.sub !== undefined) { ctx.save(); ctx.font = '9.5px "IBM Plex Mono", monospace'; ctx.fillStyle = col.muted; ctx.fillText(String(t.sub), x + 2, y + lh + 1); ctx.restore(); }
      boxes.push({ i, x, y, w: tw, h: lh - 4 }); x += tw + (opt.gap || 4);
    });
    ctx.restore();
    return { boxes, bottom: y + lh };
  };
  /* category palette (8 colours) as rgba with alpha */
  /* ranked probability bars as HTML */
  Lab.probBars = function (p, names, max) {
    const order = p.map((v, i) => i).sort((a, b) => p[b] - p[a]).slice(0, max || p.length);
    return '<div class="probs">' + order.map((i, r) => `<div class="pr${r === 0 ? ' pr-top' : ''}"><span>${names[i]}</span><span class="tr"><span style="width:${(p[i] * 100).toFixed(1)}%"></span></span><span class="n">${Math.round(p[i] * 100)}%</span></div>`).join('') + '</div>';
  };
  Lab.kcol = function (k, a) { const c = Lab.hexRgb(Lab.cssVar('--k' + (k % 8))); return `rgba(${c[0]},${c[1]},${c[2]},${a === undefined ? 1 : a})`; };
  Lab.esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));
})();
/* labelled image sets for the CNN labs */
(function () {
  const Lab = window.Lab;
  Lab.IMAGE_SETS = {
    digits: { label: 'Digits 0–9', names: ['0', '1', '2', '3', '4', '5', '6', '7', '8', '9'], make: (k, s, d, r) => Lab.makeDigit(k, s, d, r) },
    shapes: { label: 'Four shapes', names: ['circle', 'square', 'triangle', 'cross'], make: (k, s, d, r) => Lab.makeShape(['circle', 'square', 'triangle', 'cross'][k], s, d, r) },
    clutter: { label: 'Shapes in clutter', names: ['circle', 'square', 'triangle', 'cross'], make: (k, s, d, r) => Lab.makeShape(['circle', 'square', 'triangle', 'cross'][k], s, d, r, { clutter: 6, scale: 0.7, shift: 1.6 }) },
    bars: { label: 'Bars, crosses, squares, rings', names: ['bar', 'cross', 'square', 'ring'], make: (k, s, d, r) => Lab.makeShape(['bar', 'cross', 'square', 'ring'][k], s, d, r) }
  };
  Lab.makeImages = function (kind, n, size, distort, r) {
    const S = Lab.IMAGE_SETS[kind], K = S.names.length, X = [], y = [];
    for (let i = 0; i < n; i++) { const k = i % K; X.push({ c: 1, h: size, w: size, d: S.make(k, size, distort, r) }); y.push(k); }
    return { X, y, names: S.names };
  };
  Lab.imageThumb = function (kind) { return function (c, col) { const r = Lab.rng(4), S = Lab.IMAGE_SETS[kind]; for (let i = 0; i < 4; i++) { const t = S.make(i % S.names.length, 16, 0.4, r); Lab.drawMap(c, t, 16, 16, (i % 2) * 72, Math.floor(i / 2) * 72, 72, 72, { gray: true, lo: 0, hi: 1, frame: false, col }); } }; };
  /* confusion matrix table for many classes */
  Lab.cmTable = function (M, names) {
    const K = names.length; let h = '<div class="scroll"><table class="cm" style="font-size:11px"><tr><th>true ↓</th>' + names.map((n) => `<th>${n}</th>`).join('') + '</tr>';
    for (let a = 0; a < K; a++) h += `<tr><th>${names[a]}</th>` + M[a].map((v, b) => `<td class="${a === b ? 'diag' : ''}" style="${v && a !== b ? 'color:var(--bad)' : ''}">${v || ''}</td>`).join('') + '</tr>';
    return h + '</table></div>';
  };
})();
