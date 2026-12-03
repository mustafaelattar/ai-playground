/* Module 1 lab engine: datasets, train/test split, plotting, metrics and the page builder.
   Every algorithm page calls Lab.page({...}) with its parameters and a train() function. */
(function () {
  'use strict';
  const Lab = (window.Lab = {});

  Lab.ALGOS = [
    { id: 'linear-regression', num: '1.1', name: 'Linear regression' },
    { id: 'polynomial-regression', num: '1.2', name: 'Polynomial regression' },
    { id: 'logistic-regression', num: '1.3', name: 'Logistic regression' },
    { id: 'knn', num: '1.4', name: 'k-Nearest Neighbours' },
    { id: 'naive-bayes', num: '1.5', name: 'Naive Bayes' },
    { id: 'decision-tree', num: '1.6', name: 'Decision tree' },
    { id: 'random-forest', num: '1.7', name: 'Random forest' },
    { id: 'boosting', num: '1.8', name: 'Boosting (AdaBoost)' },
    { id: 'linear-svm', num: '1.9', name: 'Linear SVM' },
    { id: 'kernel-svm', num: '1.10', name: 'Kernel SVM' },
    { id: 'ridge-lasso', num: '1.11', name: 'Ridge and Lasso' }
  ];
  Lab.CLASS_NAMES = ['A', 'B', 'C'];

  /* ---------- random numbers ---------- */
  Lab.rng = function (seed) {
    let a = seed >>> 0;
    return function () {
      a |= 0; a = (a + 0x6d2b79f5) | 0;
      let t = Math.imul(a ^ (a >>> 15), 1 | a);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  };
  const gauss = (Lab.gauss = function (r) {
    let u = 0;
    while (u === 0) u = r();
    return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * r());
  });
  const shuffle = (Lab.shuffle = function (a, r) {
    for (let i = a.length - 1; i > 0; i--) {
      const j = Math.floor(r() * (i + 1));
      const t = a[i]; a[i] = a[j]; a[j] = t;
    }
    return a;
  });

  /* ---------- datasets ---------- */
  Lab.CLASS_SETS = {
    blobs: { label: 'Two blobs', k: 2, gen(n, s, r) {
      const X = [], y = [];
      for (let i = 0; i < n; i++) {
        const c = i % 2, sd = 0.1 + 0.32 * s;
        X.push([(c ? 0.42 : -0.42) + gauss(r) * sd, (c ? 0.3 : -0.3) + gauss(r) * sd]); y.push(c);
      }
      return { X, y };
    } },
    three: { label: 'Three blobs', k: 3, gen(n, s, r) {
      const X = [], y = [];
      for (let i = 0; i < n; i++) {
        const c = i % 3, a = Math.PI / 2 + (c * 2 * Math.PI) / 3, sd = 0.1 + 0.28 * s;
        X.push([0.5 * Math.cos(a) + gauss(r) * sd, 0.5 * Math.sin(a) - 0.08 + gauss(r) * sd]); y.push(c);
      }
      return { X, y };
    } },
    xor: { label: 'XOR corners', k: 2, gen(n, s, r) {
      const X = [], y = [];
      for (let i = 0; i < n; i++) {
        let a, b;
        do { a = r() * 1.8 - 0.9; b = r() * 1.8 - 0.9; } while (Math.abs(a) < 0.08 || Math.abs(b) < 0.08);
        y.push(a * b > 0 ? 0 : 1);
        X.push([a + gauss(r) * s * 0.22, b + gauss(r) * s * 0.22]);
      }
      return { X, y };
    } },
    circles: { label: 'Circle in a ring', k: 2, gen(n, s, r) {
      const X = [], y = [];
      for (let i = 0; i < n; i++) {
        const c = i % 2, t = r() * 2 * Math.PI, rad = (c ? 0.78 : 0.32) + gauss(r) * (0.03 + 0.17 * s);
        X.push([rad * Math.cos(t), rad * Math.sin(t)]); y.push(c);
      }
      return { X, y };
    } },
    moons: { label: 'Two moons', k: 2, gen(n, s, r) {
      const X = [], y = [];
      for (let i = 0; i < n; i++) {
        const c = i % 2, t = r() * Math.PI, sd = 0.04 + 0.24 * s;
        let x = c ? 1 - Math.cos(t) : Math.cos(t), yy = c ? 0.5 - Math.sin(t) : Math.sin(t);
        x += gauss(r) * sd; yy += gauss(r) * sd;
        X.push([(x - 0.5) * 0.78, (yy - 0.25) * 0.95]); y.push(c);
      }
      return { X, y };
    } },
    spiral: { label: 'Spiral', k: 2, gen(n, s, r) {
      const X = [], y = [];
      for (let i = 0; i < n; i++) {
        const c = i % 2, t = 0.1 + 0.9 * Math.sqrt(r()), a = t * 3.1 * Math.PI + c * Math.PI, sd = 0.01 + 0.1 * s;
        X.push([0.88 * t * Math.cos(a) + gauss(r) * sd, 0.88 * t * Math.sin(a) + gauss(r) * sd]); y.push(c);
      }
      return { X, y };
    } }
  };
  Lab.REG_SETS = {
    linear: { label: 'Straight line', f: (x) => 0.55 * x + 0.1 },
    quadratic: { label: 'Parabola', f: (x) => 1.1 * x * x - 0.45 },
    cubic: { label: 'S-curve', f: (x) => 1.6 * x * x * x - 1.1 * x },
    sine: { label: 'Wave', f: (x) => 0.65 * Math.sin(3.2 * x) },
    step: { label: 'Step', f: (x) => (x < 0 ? -0.45 : 0.45) },
    noisy: { label: 'Pure noise', f: () => 0 }
  };
  function genReg(key, n, s, r) {
    const f = Lab.REG_SETS[key].f, X = [], y = [];
    for (let i = 0; i < n; i++) {
      const x = r() * 2 - 1;
      X.push(x); y.push(f(x) + gauss(r) * (key === 'noisy' ? 0.15 + 0.35 * s : 0.02 + 0.33 * s));
    }
    return { X, y };
  }
  Lab.genReg = genReg;
  function split(X, y, frac, r) {
    const idx = shuffle(X.map((_, i) => i), r);
    const nt = Math.max(1, Math.round(X.length * frac));
    const te = idx.slice(0, nt), tr = idx.slice(nt);
    return { Xtr: tr.map((i) => X[i]), ytr: tr.map((i) => y[i]), Xte: te.map((i) => X[i]), yte: te.map((i) => y[i]) };
  }

  /* ---------- math helpers ---------- */
  Lab.dot = (a, b) => { let s = 0; for (let i = 0; i < a.length; i++) s += a[i] * b[i]; return s; };
  Lab.argmax = (a) => { let b = 0; for (let i = 1; i < a.length; i++) if (a[i] > a[b]) b = i; return b; };
  Lab.softmax = (z) => { const m = Math.max(...z); const e = z.map((v) => Math.exp(v - m)); const s = e.reduce((a, b) => a + b, 0); return e.map((v) => v / s); };
  Lab.solve = function (A, b) {
    const n = b.length, M = A.map((row, i) => row.slice().concat([b[i]]));
    for (let c = 0; c < n; c++) {
      let p = c;
      for (let r = c + 1; r < n; r++) if (Math.abs(M[r][c]) > Math.abs(M[p][c])) p = r;
      const t = M[c]; M[c] = M[p]; M[p] = t;
      const v = M[c][c];
      if (Math.abs(v) < 1e-15) continue;
      for (let r = 0; r < n; r++) {
        if (r === c) continue;
        const f = M[r][c] / v;
        if (f === 0) continue;
        for (let k = c; k <= n; k++) M[r][k] -= f * M[c][k];
      }
    }
    return M.map((row, i) => (Math.abs(row[i]) < 1e-15 ? 0 : row[n] / row[i]));
  };
  /* least squares with optional ridge penalty lam (not applied to column 0 if skipFirst) */
  Lab.lstsq = function (F, y, lam, skipFirst) {
    const d = F[0].length, A = [], b = new Array(d).fill(0);
    for (let a = 0; a < d; a++) A.push(new Array(d).fill(0));
    for (let i = 0; i < F.length; i++) {
      const f = F[i];
      for (let a = 0; a < d; a++) { b[a] += f[a] * y[i]; for (let c = 0; c < d; c++) A[a][c] += f[a] * f[c]; }
    }
    for (let a = skipFirst ? 1 : 0; a < d; a++) A[a][a] += lam || 0;
    return Lab.solve(A, b);
  };
  Lab.poly1 = (x, deg) => { const f = [1]; for (let k = 1; k <= deg; k++) f.push(f[k - 1] * x); return f; };
  /* all monomials of x1, x2 of total degree 1..deg (no bias) */
  Lab.poly2 = (p, deg) => {
    const f = [];
    for (let d = 1; d <= deg; d++) for (let i = d; i >= 0; i--) f.push(Math.pow(p[0], i) * Math.pow(p[1], d - i));
    return f;
  };
  Lab.fmt = function (v, d) {
    if (!isFinite(v)) return '∞';
    d = d === undefined ? 3 : d;
    const a = Math.abs(v);
    if (a !== 0 && (a < 0.001 || a >= 10000)) return v.toExponential(1).replace('-', '−');
    return v.toFixed(d).replace('-', '−');
  };

  /* ---------- decision tree (shared by tree, forest, boosting) ---------- */
  Lab.buildTree = function (X, y, K, opt) {
    const n = X.length, d = X[0].length, w = opt.w || new Array(n).fill(1);
    const imp = opt.criterion === 'entropy'
      ? (c, t) => { let s = 0; for (const v of c) if (v > 0) { const p = v / t; s -= p * Math.log2(p); } return s; }
      : (c, t) => { let s = 1; for (const v of c) { const p = v / t; s -= p * p; } return s; };
    const stats = { nodes: 0, leaves: 0, depth: 0 };
    function build(idx, depth) {
      const c = new Array(K).fill(0);
      for (const i of idx) c[y[i]] += w[i];
      const tot = c.reduce((a, b) => a + b, 0);
      const node = { counts: c, total: tot, n: idx.length, depth, impurity: imp(c, tot) };
      stats.nodes++; stats.depth = Math.max(stats.depth, depth);
      const pure = c.filter((v) => v > 1e-12).length <= 1;
      if (pure || depth >= opt.maxDepth || idx.length < (opt.minSplit || 2)) { node.leaf = true; stats.leaves++; return node; }
      let feats = [...Array(d).keys()];
      if (opt.maxFeatures && opt.maxFeatures < d) feats = shuffle(feats, opt.rng).slice(0, opt.maxFeatures);
      const minLeaf = opt.minLeaf || 1;
      let best = null;
      for (const f of feats) {
        const s = idx.slice().sort((a, b) => X[a][f] - X[b][f]);
        const L = new Array(K).fill(0), R = c.slice();
        let lt = 0, rt = tot;
        for (let k = 0; k < s.length - 1; k++) {
          const i = s[k];
          L[y[i]] += w[i]; lt += w[i]; R[y[i]] -= w[i]; rt -= w[i];
          const a = X[i][f], b = X[s[k + 1]][f];
          if (b - a < 1e-12 || k + 1 < minLeaf || s.length - k - 1 < minLeaf) continue;
          const score = (lt * imp(L, lt) + rt * imp(R, Math.max(rt, 1e-12))) / tot;
          if (!best || score < best.score) best = { score, f, thr: (a + b) / 2 };
        }
      }
      if (!best || best.score >= node.impurity - 1e-12) { node.leaf = true; stats.leaves++; return node; }
      node.feature = best.f; node.thr = best.thr;
      node.left = build(idx.filter((i) => X[i][best.f] <= best.thr), depth + 1);
      node.right = build(idx.filter((i) => X[i][best.f] > best.thr), depth + 1);
      return node;
    }
    const root = build([...Array(n).keys()], 0);
    return {
      root, stats,
      proba(x) { let nd = root; while (!nd.leaf) nd = x[nd.feature] <= nd.thr ? nd.left : nd.right; return nd.counts.map((v) => v / nd.total); },
      predict(x) { return Lab.argmax(this.proba(x)); }
    };
  };
  Lab.treeHTML = function (root, maxShow) {
    const names = ['x₁', 'x₂'];
    const sw = (k) => `<span class="cls" style="background:var(--c${k})"></span>`;
    function li(nd) {
      const k = Lab.argmax(nd.counts);
      const pct = Math.round((100 * nd.counts[k]) / nd.total);
      if (nd.leaf) return `<li class="leaf">${sw(k)}predict ${Lab.CLASS_NAMES[k]} · ${nd.n} pts · ${pct}% pure</li>`;
      if (nd.depth >= maxShow) return `<li class="leaf">… ${nd.n} pts below (deeper splits hidden)</li>`;
      return `<li><span class="q">${names[nd.feature]} ≤ ${Lab.fmt(nd.thr, 2)} ?</span> <span class="leaf">${nd.n} pts</span><ul>` +
        `<li><span class="leaf">yes →</span></li>${li(nd.left)}<li><span class="leaf">no →</span></li>${li(nd.right)}</ul></li>`;
    }
    return `<ul class="tree">${li(root)}</ul>`;
  };
  Lab.drawTreeSplits = function (ctx, plot, root, color) {
    const D = plot.dom;
    ctx.save(); ctx.strokeStyle = color; ctx.lineWidth = 1.2; ctx.setLineDash([4, 3]);
    (function rec(nd, x0, x1, y0, y1) {
      if (!nd || nd.leaf) return;
      ctx.beginPath();
      if (nd.feature === 0) { const t = Math.min(Math.max(nd.thr, x0), x1); ctx.moveTo(plot.sx(t), plot.sy(y0)); ctx.lineTo(plot.sx(t), plot.sy(y1)); ctx.stroke(); rec(nd.left, x0, t, y0, y1); rec(nd.right, t, x1, y0, y1); }
      else { const t = Math.min(Math.max(nd.thr, y0), y1); ctx.moveTo(plot.sx(x0), plot.sy(t)); ctx.lineTo(plot.sx(x1), plot.sy(t)); ctx.stroke(); rec(nd.left, x0, x1, y0, t); rec(nd.right, x0, x1, t, y1); }
    })(root, D.x0, D.x1, D.y0, D.y1);
    ctx.restore();
  };

  /* ---------- colours from CSS tokens ---------- */
  function cssVar(name) { return getComputedStyle(document.documentElement).getPropertyValue(name).trim(); }
  function hexRgb(h) {
    h = h.replace('#', '');
    if (h.length === 3) h = h.split('').map((c) => c + c).join('');
    const n = parseInt(h, 16);
    return [(n >> 16) & 255, (n >> 8) & 255, n & 255];
  }
  Lab.colors = function () {
    const c = { classes: [cssVar('--c0'), cssVar('--c1'), cssVar('--c2')], ink: cssVar('--ink'), muted: cssVar('--muted'), plot: cssVar('--plot'), grid: cssVar('--grid'), accent: cssVar('--accent'), bad: cssVar('--bad'), surface: cssVar('--surface'), line: cssVar('--line'), good: cssVar('--good') };
    c.c0 = c.classes[0]; c.c1 = c.classes[1]; c.c2 = c.classes[2]; c.rgb = c.classes.map(hexRgb); c.plotRgb = hexRgb(c.plot);
    return c;
  };

  /* ---------- plot ---------- */
  function Plot(canvas, kind) {
    this.c = canvas; this.kind = kind;
    this.dom = kind === 'regression' ? { x0: -1.1, x1: 1.1, y0: -1.3, y1: 1.3 } : { x0: -1.15, x1: 1.15, y0: -1.15, y1: 1.15 };
    this.resize();
  }
  Plot.prototype.resize = function () {
    const fb = Lab.fitBox(this.c);
    let w = Math.max(200, this.c.parentNode.clientWidth), h = this.kind === 'regression' ? Math.round(w * 0.62) : w;
    if (fb) {
      if (this.kind === 'regression') { w = Math.max(200, fb.w); h = Math.max(160, Math.min(fb.h, Math.round(w * 0.8))); }
      else { w = h = Math.max(200, Math.min(fb.w, fb.h)); }
      this.c.style.width = w + 'px';
    }
    const dpr = window.devicePixelRatio || 1;
    this.c.width = Math.round(w * dpr); this.c.height = Math.round(h * dpr);
    this.c.style.height = h + 'px';
    this.w = w; this.h = h; this.dpr = dpr;
    this.ctx = this.c.getContext('2d'); this.ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  };
  Plot.prototype.sx = function (x) { const D = this.dom; return ((x - D.x0) / (D.x1 - D.x0)) * this.w; };
  Plot.prototype.sy = function (y) { const D = this.dom; return this.h - ((y - D.y0) / (D.y1 - D.y0)) * this.h; };
  Plot.prototype.ix = function (px) { const D = this.dom; return D.x0 + (px / this.w) * (D.x1 - D.x0); };
  Plot.prototype.iy = function (py) { const D = this.dom; return D.y0 + ((this.h - py) / this.h) * (D.y1 - D.y0); };

  function drawGrid(plot, col) {
    const ctx = plot.ctx, D = plot.dom;
    ctx.save(); ctx.strokeStyle = col.grid; ctx.lineWidth = 1;
    ctx.font = '10.5px "IBM Plex Mono", monospace'; ctx.fillStyle = col.muted;
    for (let v = -1; v <= 1.001; v += 0.5) {
      const x = Math.round(plot.sx(v)) + 0.5, y = Math.round(plot.sy(v)) + 0.5;
      ctx.beginPath(); ctx.moveTo(x, 0); ctx.lineTo(x, plot.h); ctx.stroke();
      if (v >= D.y0 && v <= D.y1) { ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(plot.w, y); ctx.stroke(); }
      const lab = v === 0 ? '0' : Lab.fmt(v, 1);
      ctx.fillText(lab, x + 3, plot.h - 5);
      if (v !== -1 || plot.kind === 'regression') ctx.fillText(lab, 4, y - 3);
    }
    ctx.fillStyle = col.ink; ctx.font = '600 12px "IBM Plex Sans", sans-serif';
    ctx.fillText(plot.kind === 'regression' ? 'x →' : 'x₁ →', plot.w - 38, plot.h - 18);
    ctx.fillText(plot.kind === 'regression' ? '↑ y' : '↑ x₂', 8, 16);
    ctx.restore();
  }
  function paintRegions(plot, model, K, col) {
    const R = 110, D = plot.dom;
    const off = document.createElement('canvas'); off.width = R; off.height = R;
    const octx = off.getContext('2d'), img = octx.createImageData(R, R), bg = col.plotRgb;
    for (let j = 0; j < R; j++) {
      for (let i = 0; i < R; i++) {
        const x = D.x0 + ((i + 0.5) / R) * (D.x1 - D.x0), y = D.y1 - ((j + 0.5) / R) * (D.y1 - D.y0);
        let p = model.proba ? model.proba([x, y]) : null;
        if (!p) { p = new Array(K).fill(0); p[model.predict([x, y])] = 1; }
        const m = Math.max(...p), conf = K > 1 ? (m - 1 / K) / (1 - 1 / K) : 1;
        const a = 0.14 + 0.36 * Math.max(0, Math.min(1, conf));
        let r = 0, g = 0, b = 0;
        for (let k = 0; k < K; k++) { r += p[k] * col.rgb[k][0]; g += p[k] * col.rgb[k][1]; b += p[k] * col.rgb[k][2]; }
        const o = (j * R + i) * 4;
        img.data[o] = bg[0] * (1 - a) + r * a; img.data[o + 1] = bg[1] * (1 - a) + g * a; img.data[o + 2] = bg[2] * (1 - a) + b * a; img.data[o + 3] = 255;
      }
    }
    octx.putImageData(img, 0, 0);
    plot.ctx.save(); plot.ctx.imageSmoothingEnabled = true; plot.ctx.drawImage(off, 0, 0, plot.w, plot.h); plot.ctx.restore();
  }
  /* marching squares contour of fn(x)=level */
  Lab.contour = function (ctx, plot, fn, level, style) {
    const G = 90, D = plot.dom, v = [];
    for (let j = 0; j <= G; j++) { const row = []; for (let i = 0; i <= G; i++) row.push(fn([D.x0 + (i / G) * (D.x1 - D.x0), D.y0 + (j / G) * (D.y1 - D.y0)]) - level); v.push(row); }
    const px = (i) => plot.sx(D.x0 + (i / G) * (D.x1 - D.x0)), py = (j) => plot.sy(D.y0 + (j / G) * (D.y1 - D.y0));
    ctx.save(); ctx.strokeStyle = style.color; ctx.lineWidth = style.width || 2; ctx.setLineDash(style.dash || []);
    ctx.beginPath();
    for (let j = 0; j < G; j++) for (let i = 0; i < G; i++) {
      const a = v[j][i], b = v[j][i + 1], c = v[j + 1][i + 1], d = v[j + 1][i], pts = [];
      const cross = (p, q, x1, y1, x2, y2) => { if ((p > 0) !== (q > 0)) { const t = p / (p - q); pts.push([x1 + (x2 - x1) * t, y1 + (y2 - y1) * t]); } };
      cross(a, b, px(i), py(j), px(i + 1), py(j));
      cross(b, c, px(i + 1), py(j), px(i + 1), py(j + 1));
      cross(c, d, px(i + 1), py(j + 1), px(i), py(j + 1));
      cross(d, a, px(i), py(j + 1), px(i), py(j));
      for (let k = 0; k + 1 < pts.length; k += 2) { ctx.moveTo(pts[k][0], pts[k][1]); ctx.lineTo(pts[k + 1][0], pts[k + 1][1]); }
    }
    ctx.stroke(); ctx.restore();
  };

  /* ---------- small line chart ---------- */
  Lab.lineChart = function (canvas, cfg) {
    if (cfg.xy) return Lab.xyChart(canvas, cfg);
    const col = Lab.colors(), dpr = window.devicePixelRatio || 1;
    const w = canvas.clientWidth || 300, h = canvas.clientHeight || 190;
    canvas.width = w * dpr; canvas.height = h * dpr;
    const ctx = canvas.getContext('2d'); ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    const L = 46, Rm = 10, T = 10, B = 26, pw = w - L - Rm, ph = h - T - B;
    const all = [].concat(...cfg.series.map((s) => s.values)).filter((v) => isFinite(v));
    if (!all.length) return;
    let lo = cfg.yMin !== undefined ? cfg.yMin : Math.min(...all), hi = Math.max(...all);
    if (cfg.yMax !== undefined) hi = Math.min(hi, cfg.yMax);
    if (hi - lo < 1e-9) { hi = lo + 1; }
    const n = Math.max(...cfg.series.map((s) => s.values.length));
    const xs = cfg.xs || [...Array(n).keys()].map((i) => i + 1);
    const X = (i) => L + (n === 1 ? pw / 2 : (i / (n - 1)) * pw), Y = (v) => T + ph - ((Math.min(v, hi) - lo) / (hi - lo)) * ph;
    ctx.font = '10.5px "IBM Plex Mono", monospace'; ctx.fillStyle = col.muted; ctx.strokeStyle = col.grid; ctx.lineWidth = 1;
    for (let t = 0; t <= 4; t++) { const v = lo + ((hi - lo) * t) / 4, y = Math.round(Y(v)) + 0.5; ctx.beginPath(); ctx.moveTo(L, y); ctx.lineTo(L + pw, y); ctx.stroke(); ctx.fillText(Lab.fmt(v, hi - lo < 0.1 ? 3 : 2), 2, y + 3); }
    const ticks = Math.min(n, 6);
    for (let t = 0; t < ticks; t++) { const i = Math.round((t * (n - 1)) / Math.max(1, ticks - 1)); ctx.fillText(String(xs[i]), X(i) - 6, h - 10); }
    if (cfg.xlabel) { ctx.textAlign = 'right'; ctx.fillText(cfg.xlabel + ' →', L + pw, T + 10); ctx.textAlign = 'left'; }
    if (cfg.marker !== undefined) { ctx.strokeStyle = col.muted; ctx.setLineDash([3, 3]); ctx.beginPath(); ctx.moveTo(X(cfg.marker), T); ctx.lineTo(X(cfg.marker), T + ph); ctx.stroke(); ctx.setLineDash([]); }
    cfg.series.forEach((s) => {
      ctx.strokeStyle = col[s.color] || s.color; ctx.lineWidth = 2; ctx.beginPath();
      let started = false;
      s.values.forEach((v, i) => { if (!isFinite(v)) return; if (!started) { ctx.moveTo(X(i), Y(v)); started = true; } else ctx.lineTo(X(i), Y(v)); });
      ctx.stroke();
      const li = s.values.length - 1;
      if (isFinite(s.values[li])) { ctx.fillStyle = col[s.color] || s.color; ctx.beginPath(); ctx.arc(X(li), Y(s.values[li]), 3, 0, 7); ctx.fill(); }
    });
  };

  Lab.Plot = Plot; Lab.drawGrid = drawGrid; Lab.cssVar = cssVar; Lab.hexRgb = hexRgb;
  /* x-y chart: series carry points [[x, y], ...]; ranges cfg.xr, cfg.yr */
  Lab.xyChart = function (canvas, cfg) {
    const col = Lab.colors(), dpr = window.devicePixelRatio || 1;
    const w = canvas.clientWidth || 300, h = canvas.clientHeight || 190;
    canvas.width = w * dpr; canvas.height = h * dpr;
    const ctx = canvas.getContext('2d'); ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    const L = 44, Rm = 10, T = 10, B = 26, pw = w - L - Rm, ph = h - T - B;
    const xr = cfg.xr || [0, 1], yr = cfg.yr || [0, 1];
    const X = (v) => L + ((v - xr[0]) / (xr[1] - xr[0])) * pw, Y = (v) => T + ph - ((Math.max(yr[0], Math.min(yr[1], v)) - yr[0]) / (yr[1] - yr[0])) * ph;
    ctx.font = '10.5px "IBM Plex Mono", monospace'; ctx.fillStyle = col.muted; ctx.strokeStyle = col.grid; ctx.lineWidth = 1;
    for (let t = 0; t <= 4; t++) {
      const vy = yr[0] + ((yr[1] - yr[0]) * t) / 4, y = Math.round(Y(vy)) + 0.5;
      ctx.beginPath(); ctx.moveTo(L, y); ctx.lineTo(L + pw, y); ctx.stroke(); ctx.fillText(Lab.fmt(vy, 2), 2, y + 3);
      const vx = xr[0] + ((xr[1] - xr[0]) * t) / 4, x = Math.round(X(vx)) + 0.5;
      ctx.beginPath(); ctx.moveTo(x, T); ctx.lineTo(x, T + ph); ctx.stroke(); ctx.fillText(Lab.fmt(vx, 1), x - 8, h - 10);
    }
    if (cfg.xlabel) { ctx.textAlign = 'right'; ctx.fillText(cfg.xlabel + ' →', L + pw, h - 0.5); ctx.textAlign = 'left'; }
    if (cfg.ylabel) ctx.fillText('↑ ' + cfg.ylabel, L + 4, T + 10);
    if (cfg.diag) { ctx.setLineDash([4, 4]); ctx.strokeStyle = col.muted; ctx.beginPath(); ctx.moveTo(X(xr[0]), Y(yr[0])); ctx.lineTo(X(xr[1]), Y(yr[1])); ctx.stroke(); ctx.setLineDash([]); }
    if (cfg.zero) { ctx.strokeStyle = col.muted; ctx.beginPath(); ctx.moveTo(X(0), T); ctx.lineTo(X(0), T + ph); ctx.moveTo(L, Y(0)); ctx.lineTo(L + pw, Y(0)); ctx.stroke(); }
    cfg.series.forEach((s) => {
      ctx.strokeStyle = col[s.color] || s.color; ctx.lineWidth = s.width || 2; ctx.setLineDash(s.dash || []); ctx.beginPath();
      s.points.forEach((p, i) => (i ? ctx.lineTo(X(p[0]), Y(p[1])) : ctx.moveTo(X(p[0]), Y(p[1])))); ctx.stroke(); ctx.setLineDash([]);
    });
    (cfg.dots || []).forEach((d) => { ctx.fillStyle = col[d.color] || d.color || col.ink; ctx.beginPath(); ctx.arc(X(d.x), Y(d.y), 5, 0, 7); ctx.fill(); });
  };
  /* ---------- metrics ---------- */
  function accuracy(model, X, y) { if (!X.length) return NaN; let c = 0; for (let i = 0; i < X.length; i++) if (model.predict(X[i]) === y[i]) c++; return c / X.length; }
  function mse(model, X, y) { if (!X.length) return NaN; let s = 0; for (let i = 0; i < X.length; i++) { const e = model.predict(X[i]) - y[i]; s += e * e; } return s / X.length; }
  function r2(model, X, y) { const m = y.reduce((a, b) => a + b, 0) / y.length; let ss = 0; for (const v of y) ss += (v - m) * (v - m); return 1 - (mse(model, X, y) * y.length) / ss; }

  /* ---------- page builder ---------- */
  const $ = (tag, attrs, html) => { const e = document.createElement(tag); if (attrs) for (const k in attrs) e.setAttribute(k, attrs[k]); if (html !== undefined) e.innerHTML = html; return e; };

  /* ---------- one-screen workbench: shared by Lab.page and Lab.unsup ----------
     Each method family gets its own panel title, control groups, action name and data label.
     Lab.PROFILES[id] says which family a lab belongs to and how its parameters are grouped.
     Parameters listed under `view` move below the plot: they change the picture, not the model. */
  Lab.FAMILIES = {
    classifier: { tag: 'Classification', panel: 'Classifier settings', data: 'Labelled points', action: 'Train & test', scores: 'Accuracy' },
    regressor: { tag: 'Regression', panel: 'Regression settings', data: 'Points to fit', action: 'Fit & test', scores: 'Error' },
    clusterer: { tag: 'Clustering', panel: 'Clustering settings', data: 'Unlabelled points', action: 'Find clusters', scores: 'Quality' },
    projector: { tag: 'Feature extraction', panel: 'Projection settings', data: 'High-dimensional data', action: 'Project the data', scores: 'Quality' },
    detector: { tag: 'Anomaly detection', panel: 'Detector settings', data: 'Points with hidden outliers', action: 'Score the points', scores: 'Detection' },
    rules: { tag: 'Association rules', panel: 'Rule mining settings', data: 'Shopping baskets', action: 'Mine rules', scores: 'Rules' },
    optimiser: { tag: 'Optimisation', panel: 'Optimiser settings', data: 'Points to fit', action: 'Run descent', scores: 'Result' },
    matcher: { tag: 'Data as vectors', panel: 'Matching settings', data: 'Data table', action: 'Match rows', scores: 'Matching' },
    network: { tag: 'Neural network', panel: 'Network settings', data: 'Labelled points', action: 'Train network', scores: 'Accuracy' },
    vision: { tag: 'Computer vision', panel: 'Settings', data: 'Image', action: 'Run', scores: 'Result' },
    language: { tag: 'Language', panel: 'Settings', data: 'Text', action: 'Run', scores: 'Result' },
    sequence: { tag: 'Sequence model', panel: 'Network settings', data: 'Sequences', action: 'Train network', scores: 'Accuracy' }
  };
  Lab.PROFILES = {
    /* Module 0: foundations */
    'vectors': { family: 'matcher', groups: [['Plot axes', ['xf', 'yf']], ['How rows are compared', ['use', 'scale']], ['Inspect', ['row']]], action: 'Match test rows' },
    'distance': { family: 'classifier', panel: 'Similarity settings', groups: [['Similarity', ['metric']], ['Voting', ['k']]], action: 'Classify & test' },
    'loss': { family: 'regressor', panel: 'Loss settings', groups: [['Loss function', ['loss', 'delta']], ['Line to score', ['mode', 'w', 'b']]], action: 'Fit & score' },
    'gradient-descent': { family: 'optimiser', groups: [['Optimiser', ['method', 'lr', 'steps']], ['Starting point', ['w0', 'b0']]], view: ['frame'] },
    'cross-validation': { family: 'regressor', panel: 'Validation settings', groups: [['Model complexity', ['deg']], ['Validation', ['k']]], view: ['folds'], action: 'Cross-validate' },
    'bias-variance': { family: 'regressor', panel: 'Experiment settings', groups: [['Model complexity', ['deg', 'lam']], ['Experiment', ['R']]], action: 'Run experiment' },
    'metrics': { family: 'classifier', panel: 'Evaluation settings', groups: [['Decision threshold', ['thr']], ['Model', ['deg']]], action: 'Train & evaluate' },
    'feature-scaling': { family: 'optimiser', groups: [['Preprocessing', ['scale']], ['Optimiser', ['lr', 'steps']]], view: ['frame'] },
    /* Module 1: supervised */
    'linear-regression': { family: 'regressor', groups: [['Solver', ['method', 'lr', 'epochs']]], view: ['residuals'] },
    'polynomial-regression': { family: 'regressor', groups: [['Model complexity', ['deg']]] },
    'logistic-regression': { family: 'classifier', groups: [['Model', ['deg', 'l2']], ['Gradient descent', ['lr', 'epochs']]] },
    'knn': { family: 'classifier', groups: [['Neighbours', ['k', 'weight']], ['Distance', ['metric']]], action: 'Classify & test' },
    'naive-bayes': { family: 'classifier', groups: [['Probability model', ['smooth', 'priors']]], view: ['ellipses'] },
    'decision-tree': { family: 'classifier', groups: [['Tree growth', ['maxDepth', 'minLeaf']], ['Split rule', ['criterion']]], view: ['splits'], action: 'Grow tree & test' },
    'random-forest': { family: 'classifier', groups: [['Forest', ['trees', 'bootstrap', 'maxFeatures']], ['Each tree', ['maxDepth']]], view: ['single', 'which'], action: 'Grow forest & test' },
    'boosting': { family: 'classifier', groups: [['Ensemble', ['rounds', 'lr']], ['Weak learner', ['depth']]], view: ['halos'], action: 'Boost & test' },
    'linear-svm': { family: 'classifier', groups: [['Margin', ['C']], ['Optimisation', ['epochs']]], view: ['margins'] },
    'kernel-svm': { family: 'classifier', groups: [['Kernel', ['kernel', 'gamma', 'degree']], ['Margin', ['C']]], view: ['margins'] },
    'ridge-lasso': { family: 'regressor', groups: [['Regularisation', ['type', 'alpha']], ['Model complexity', ['deg']]], view: ['ghost'] },
    /* Module 2: unsupervised */
    'k-means': { family: 'clusterer', groups: [['Clusters', ['k', 'init']], ['Iterations', ['iters']]], view: ['trails'] },
    'hierarchical': { family: 'clusterer', groups: [['Merging rule', ['linkage']], ['Cut the tree', ['k']]], action: 'Build tree & cut' },
    'dbscan': { family: 'clusterer', groups: [['Density', ['eps', 'minPts']]] },
    'gmm': { family: 'clusterer', groups: [['Mixture', ['k', 'cov']], ['EM algorithm', ['iters']]], action: 'Fit mixture' },
    'pca': { family: 'projector', groups: [['Components', ['keep', 'scale']]], view: ['axes', 'recon'], action: 'Find components' },
    'tsne': { family: 'projector', groups: [['Neighbourhood', ['perp']], ['Optimisation', ['iters', 'lr', 'exag']]], view: ['frame'], action: 'Run t-SNE' },
    'isolation-forest': { family: 'detector', groups: [['Forest', ['trees', 'psi']], ['Flagging', ['share']]] },
    'apriori': { family: 'rules', groups: [['Thresholds', ['sup', 'conf', 'maxLen']], ['Ranking', ['sort']]], action: 'Mine rules & test' },
    /* Module 3: neural networks */
    'perceptron': { family: 'network', groups: [['Neuron', ['feat']], ['Training', ['lr', 'epochs']]], view: ['frame'], action: 'Train neuron' },
    'activations': { family: 'network', groups: [['Architecture', ['act', 'width']], ['Training', ['lr', 'epochs']]] },
    'mlp': { family: 'network', groups: [['Architecture', ['features', 'layers', 'width', 'act']], ['Training', ['lr', 'batch', 'epochs']]], view: ['frame'] },
    'backprop': { family: 'network', groups: [['Architecture', ['hid', 'act']], ['Training', ['lr', 'epochs']]], view: ['frame', 'idx', 'dir'] },
    'optimizers': { family: 'network', panel: 'Optimiser race', groups: [['Training', ['lr', 'epochs', 'batch']]], view: ['show'], action: 'Race the optimisers' },
    'deep-networks': { family: 'network', groups: [['Architecture', ['depth', 'act', 'init', 'ln']], ['Training', ['lr', 'epochs']]] },
    'regularisation': { family: 'network', groups: [['Architecture', ['width']], ['Regularisation', ['l2', 'drop', 'early', 'patience']], ['Training', ['epochs']]] },
    /* Module 4: computer vision */
    'image-grid': { family: 'vision', panel: 'Picture settings', groups: [['Picture', ['res', 'chan']], ['Drawing', ['brush']]], view: ['nums'], action: 'Show the numbers' },
    'convolution': { family: 'vision', panel: 'Filter settings', groups: [['Filter (kernel)', ['preset', 'k']], ['After the filter', ['relu']]], view: ['res'], action: 'Apply the filter' },
    'pooling': { family: 'vision', panel: 'Pooling settings', groups: [['Pooling', ['op', 'win', 'stride']]], view: ['step'], action: 'Pool the map' },
    'cnn': { family: 'network', panel: 'CNN settings', groups: [['Architecture', ['c1', 'c2', 'k']], ['Training', ['epochs', 'lr']]], action: 'Train CNN & test' },
    'deep-cnn': { family: 'network', panel: 'Depth experiment', groups: [['Architecture', ['depth', 'w']], ['Training', ['epochs', 'lr']]], action: 'Train both networks' },
    'transfer-learning': { family: 'network', panel: 'Transfer settings', groups: [['Fine-tuning', ['unfreeze']], ['Training', ['epochs', 'lr']]], action: 'Fine-tune & compare' },
    'object-detection': { family: 'vision', panel: 'Detector settings', groups: [['Detector', ['quality']], ['Clean-up steps', ['thr', 'nms', 'iou']]], view: ['scene', 'grid'], action: 'Run the detector' },
    'segmentation': { family: 'network', panel: 'Segmentation settings', groups: [['Architecture', ['arch', 'f']], ['Training', ['epochs', 'lr']]], view: ['idx', 'show'], action: 'Train & segment' },
    'saliency': { family: 'vision', panel: 'Explanation settings', groups: [['Network', ['epochs']], ['Explanation', ['method', 'size', 'alpha']]], view: ['idx'], action: 'Train & explain' },
    'adversarial': { family: 'vision', panel: 'Attack settings', groups: [['Victim network', ['epochs']], ['Attack', ['method', 'eps', 'target']]], view: ['idx'], action: 'Train & attack' },
    /* Module 5: text and sequences */
    'bag-of-words': { family: 'language', panel: 'Vectoriser settings', groups: [['Your documents', ['text']], ['Turning words into numbers', ['weight', 'stop']]], view: ['doc'], action: 'Build the table' },
    'tokenization': { family: 'language', panel: 'Tokeniser settings', groups: [['Training text', ['text']], ['Tokeniser', ['method', 'merges']], ['Unseen words', ['probe']]], action: 'Learn the merges' },
    'n-gram': { family: 'language', panel: 'Language model settings', groups: [['Model', ['level', 'n']], ['Generating', ['start', 'samp', 'len', 'draw']]], action: 'Count & generate' },
    'word-embeddings': { family: 'language', panel: 'Embedding settings', groups: [['Learning the vectors', ['method', 'window', 'dims']], ['Analogy', ['a', 'b', 'c']]], view: ['ctxw'], action: 'Learn vectors' },
    'rnn': { family: 'sequence', groups: [['Network', ['H']], ['Training', ['mingap', 'gap', 'epochs', 'lr']], ['Read a sentence', ['mine']]], view: ['idx'], action: 'Train RNN & test' },
    'lstm-gru': { family: 'sequence', groups: [['Network', ['cell', 'H']], ['Training', ['mingap', 'gap', 'epochs', 'lr']], ['Read a sentence', ['mine']]], view: ['gate', 'idx'], action: 'Train & compare' },
    'seq2seq': { family: 'sequence', groups: [['Network', ['H']], ['Training', ['maxLen', 'steps', 'lr']], ['Try it', ['mine']]], view: ['idx'], action: 'Train encoder–decoder' },
    'hmm': { family: 'sequence', panel: 'Model assumptions', groups: [['What the decoder assumes', ['stay', 'emit']], ['The sequence', ['T', 'reroll']]], action: 'Decode', scores: 'Decoding' }
  };

  Lab.workbench = function (cfg, fallbackFamily) {
    const prof = Lab.PROFILES[cfg.id] || {};
    const fam = Object.assign({}, Lab.FAMILIES[prof.family || fallbackFamily] || Lab.FAMILIES.classifier);
    if (prof.panel) fam.panel = prof.panel;
    fam.action = (prof.action || (cfg.trainLabel ? cfg.trainLabel.replace(/&amp;/g, '&') : fam.action));
    const viewIds = prof.view || [];
    document.body.classList.add('wb');
    const root = document.getElementById('lab');
    root.className = 'lab wb-grid';
    root.dataset.family = prof.family || fallbackFamily;

    /* header: title, lead, family tag, prev/next. The old header, intro and notes are folded in. */
    const top = document.querySelector('header.top'), intro = document.querySelector('.intro'), notes = document.querySelector('.notes'), pager = document.getElementById('pager');
    const backA = top && top.querySelector('a');
    const head = $('header', { class: 'wb-head' });
    const eyebrow = intro && intro.querySelector('.eyebrow'), h1 = intro && intro.querySelector('h1'), lead = intro && intro.querySelector('.lead');
    head.innerHTML = `<a class="wb-back" href="${backA ? backA.getAttribute('href') : 'index.html'}" title="${backA ? backA.textContent.replace(/^←\s*/, '') : 'Module overview'}">←<span> Overview</span></a>` +
      `<div class="wb-title"><p class="eyebrow">${eyebrow ? eyebrow.innerHTML : ''}${eyebrow && eyebrow.textContent.toLowerCase().includes(fam.tag.toLowerCase()) ? '' : `<span class="wb-tag">${fam.tag}</span>`}</p><h1>${h1 ? h1.innerHTML : ''}</h1></div>` +
      `<p class="wb-lead">${lead ? lead.innerHTML : ''}</p>`;
    if (pager) { pager.className = 'pager wb-pager'; head.appendChild(pager); }
    if (top) top.hidden = true;
    if (intro) intro.hidden = true;
    root.parentNode.insertBefore(head, root);
    const guideParts = notes ? [...notes.children] : [];
    if (notes) notes.remove();

    /* left: the method panel */
    const controls = $('div', { class: 'panel wb-controls' });
    controls.innerHTML = `<div class="wb-ph"><h2>${fam.panel}</h2></div>`;
    const groupsEl = $('div', { class: 'wb-groups' });
    controls.appendChild(groupsEl);
    const groups = {}, groupOf = {};
    (prof.groups || [['Parameters', (cfg.params || []).map((d) => d.id)]]).forEach(([title, ids]) => {
      const g = $('fieldset', { class: 'wb-group' }, `<legend>${title}</legend>`);
      groupsEl.appendChild(g); groups[title] = g; ids.forEach((id) => { groupOf[id] = g; });
    });
    const firstGroup = groupsEl.querySelector('.wb-group');
    const tryBox = $('div', { class: 'wb-try' }); tryBox.hidden = true;
    controls.appendChild(tryBox);
    const action = $('div', { class: 'wb-action' });
    controls.appendChild(action);

    /* middle: data strip, plot, view bar */
    const stage = $('div', { class: 'wb-stage' });
    const data = $('div', { class: 'panel wb-data' }, `<div class="wb-data-h"><span class="wb-k">${fam.data}</span><b class="wb-setname"></b></div>`);
    const dataRow = $('div', { class: 'wb-data-row' });
    data.appendChild(dataRow);
    const plotCard = $('div', { class: 'panel wb-plot' });
    const plotArea = $('div', { class: 'wb-plot-area' });
    const viewbar = $('div', { class: 'wb-viewbar' });
    const viewCtl = $('div', { class: 'wb-view' });
    plotCard.appendChild(plotArea); plotCard.appendChild(viewbar);
    stage.appendChild(data); stage.appendChild(plotCard);

    /* right: results with tabs */
    const results = $('div', { class: 'panel results wb-results' });
    root.appendChild(controls); root.appendChild(stage); root.appendChild(results);

    let activeTab = null;
    function tabify(rerender) {
      const panes = [];
      const scores = $('div', { class: 'rpane' }); scores.dataset.tab = fam.scores; scores.dataset.key = 'scores';
      let nx = 0;
      const extra = results.querySelector('#extra');
      [...results.childNodes].forEach((n) => {
        if (n.nodeType === 1 && n.tagName === 'H3' && /^Results$/.test(n.textContent)) { n.remove(); return; }
        if (n.nodeType === 1 && extra && n.contains(extra)) {
          /* res-cols: keep any sibling boxes (confusion matrix) in the scores pane */
          [...n.children].forEach((c) => { if (c !== extra) scores.appendChild(c); });
          n.remove(); return;
        }
        scores.appendChild(n);
      });
      if (scores.textContent.trim() || scores.querySelector('canvas,table')) panes.push(scores);
      if (extra) {
        /* split "inside the model" content at each heading; consecutive charts share one tab */
        let cur = null;
        const kids = [...extra.childNodes];
        kids.forEach((n) => {
          const isH = n.nodeType === 1 && n.tagName === 'H3';
          if (isH) {
            const next = n.nextElementSibling, isChart = next && next.matches && next.matches('canvas.chart');
            const kindC = isChart ? (/while training|over (the )?(epochs|steps|rounds)|per (epoch|step|round)/i.test(n.textContent) ? 'train' : 'chart') : '';
            if (isChart && cur && cur.dataset.charts === kindC) { cur.appendChild(n); return; }
            cur = $('div', { class: 'rpane' });
            if (isChart) { cur.dataset.charts = kindC; cur.dataset.tab = kindC === 'train' ? 'Training' : 'Charts'; cur.dataset.key = 'charts-' + kindC; }
            else { cur.dataset.key = 'x' + nx; cur.dataset.tab = nx ? n.textContent.replace(/\s*\(.*\)$/, '').split(/[:,]/)[0].slice(0, 18) : 'Model'; nx++; }
            panes.push(cur);
          } else if (!cur) {
            if (n.nodeType === 1 || (n.textContent || '').trim()) { cur = $('div', { class: 'rpane' }); cur.dataset.tab = 'Model'; cur.dataset.key = 'x' + nx; nx++; panes.push(cur); } else return;
          }
          cur.appendChild(n);
        });
        extra.innerHTML = '';
        extra.className = 'wb-extra';
        results.appendChild(extra);
        panes.filter((p) => p !== scores).forEach((p) => extra.appendChild(p));
      }
      /* "Try this" sits next to the controls when the panel has room, otherwise it becomes a tab */
      const tryPart = guideParts.find((pt) => /try/i.test((pt.querySelector('h2') || {}).textContent || ''));
      let tryIn = false;
      if (tryPart && !window.matchMedia('(max-width: 980px)').matches) {
        const used = controls.querySelector('.wb-ph').offsetHeight + groupsEl.scrollHeight + action.offsetHeight;
        tryIn = controls.clientHeight - used >= 140;
      }
      tryBox.hidden = !tryIn;
      if (tryIn) tryBox.appendChild(tryPart);
      guideParts.forEach((part, i) => {
        if (tryIn && part === tryPart) return;
        const g = $('div', { class: 'rpane guide' }); g.dataset.key = 'guide' + i;
        const h2 = part.querySelector('h2'); g.dataset.tab = h2 ? h2.textContent : 'Guide';
        g.appendChild(part); panes.push(g); results.appendChild(g);
      });
      if (panes.includes(scores)) results.insertBefore(scores, results.firstChild);
      const tabs = $('div', { class: 'rtabs', role: 'tablist' });
      if (!panes.some((p) => p.dataset.key === activeTab)) activeTab = panes[0] && panes[0].dataset.key;
      panes.forEach((p) => {
        const b = $('button', { type: 'button', role: 'tab', 'aria-selected': String(p.dataset.key === activeTab) }, p.dataset.tab);
        b.addEventListener('click', () => { activeTab = p.dataset.key; rerender(); });
        tabs.appendChild(b);
        p.hidden = p.dataset.key !== activeTab;
      });
      results.insertBefore(tabs, results.firstChild);
    }

    return {
      fam, controls, action, data, dataRow, plotArea, viewbar, viewCtl, results, tabify,
      isView: (id) => viewIds.includes(id),
      place(d, el) {
        if (viewIds.includes(d.id)) { el.classList.add('wb-vfield'); viewCtl.appendChild(el); return; }
        (groupOf[d.id] || firstGroup).appendChild(el);
      },
      finish(legend, readout) {
        viewbar.appendChild(legend);
        if (viewCtl.children.length) viewbar.appendChild(viewCtl);
        viewbar.appendChild(readout);
        groupsEl.querySelectorAll('.wb-group').forEach((g) => { if (g.children.length < 2) g.remove(); });
      },
      setName(name) { data.querySelector('.wb-setname').textContent = name; }
    };
  };
  /* largest box a canvas may use inside the workbench (null outside it) */
  Lab.fitBox = function (canvas) {
    const box = canvas.closest && canvas.closest('.plot-fit');
    if (!box || !document.body.classList.contains('wb') || window.matchMedia('(max-width: 980px)').matches) return null;
    return { w: box.clientWidth, h: box.clientHeight };
  };


  Lab.page = function (cfg) {
    const kind = cfg.kind || 'classification';
    const sets = kind === 'regression' ? Lab.REG_SETS : Lab.CLASS_SETS;
    const allowed = cfg.datasets || Object.keys(sets);
    const st = Object.assign({ dataset: allowed[0], n: 200, noise: 0.2, test: 0.3, seed: 7 }, cfg.defaults || {});
    const root = document.getElementById('lab');
    const wb = Lab.workbench(cfg, kind === 'regression' ? 'regressor' : 'classifier');
    const ACT = wb.fam.action;

    /* --- controls --- */
    const setGrid = $('div', { class: 'sets', role: 'group', 'aria-label': 'Dataset shape' });
    allowed.forEach((key) => {
      const b = $('button', { class: 'set-btn', type: 'button', id: 'set-' + key, 'aria-pressed': String(key === st.dataset) });
      const cv = $('canvas', { width: 144, height: 144, 'aria-hidden': 'true' });
      b.appendChild(cv); b.appendChild($('span', null, sets[key].label));
      b.title = sets[key].label; b.setAttribute('aria-label', sets[key].label);
      b.addEventListener('click', () => { st.dataset = key; wb.setName(sets[key].label); setGrid.querySelectorAll('.set-btn').forEach((x) => x.setAttribute('aria-pressed', String(x === b))); regenerate(); });
      setGrid.appendChild(b);
    });
    wb.setName(sets[st.dataset].label);
    wb.dataRow.appendChild(setGrid);
    const dataFields = [
      { id: 'n', label: 'Number of points', short: 'Points', min: kind === 'regression' ? 10 : 40, max: kind === 'regression' ? 200 : 400, step: 10, fmt: (v) => v },
      { id: 'noise', label: 'Noise', min: 0, max: 1, step: 0.05, fmt: (v) => Math.round(v * 100) + '%', hint: 'More noise makes the groups overlap.' },
      { id: 'test', label: 'Held out for testing', short: 'Test share', min: 0.1, max: 0.5, step: 0.05, fmt: (v) => Math.round(v * 100) + '%', hint: 'The model never sees these points while training.' }
    ];
    dataFields.forEach((f) => {
      const el = $('div', { class: 'field' });
      el.innerHTML = `<div class="field-top"><label for="d-${f.id}" title="${f.label}">${f.short || f.label}</label><output id="o-${f.id}"></output></div><input type="range" id="d-${f.id}" min="${f.min}" max="${f.max}" step="${f.step}" value="${st[f.id]}">`;
      if (f.hint) el.title = f.hint;
      const inp = el.querySelector('input'), out = el.querySelector('output');
      out.textContent = f.fmt(st[f.id]);
      inp.addEventListener('input', () => { st[f.id] = +inp.value; out.textContent = f.fmt(st[f.id]); regenerate(); });
      wb.dataRow.appendChild(el);
    });
    const reseed = $('button', { class: 'btn', type: 'button', id: 'reseed', title: 'Draw a new random sample of the same shape' }, '↻ New sample');
    reseed.addEventListener('click', () => { st.seed = Math.floor(Math.random() * 1e9); regenerate(); });
    wb.data.querySelector('.wb-data-h').appendChild(reseed);

    const p = {}, fieldEls = {};
    function readParam(d, raw) { return d.type === 'range' ? (d.log ? Math.pow(10, +raw) : +raw) : d.type === 'check' ? raw : raw; }
    cfg.params.forEach((d) => {
      const el = $('div', { class: 'field' });
      if (d.type === 'range') {
        el.innerHTML = `<div class="field-top"><label for="p-${d.id}">${d.label}</label><output></output></div><input type="range" id="p-${d.id}" min="${d.min}" max="${d.max}" step="${d.step}" value="${d.value}">`;
      } else if (d.type === 'select') {
        el.innerHTML = `<label for="p-${d.id}">${d.label}</label><select id="p-${d.id}">${d.options.map((o) => `<option value="${o[0]}"${o[0] === d.value ? ' selected' : ''}>${o[1]}</option>`).join('')}</select>`;
      } else {
        el.innerHTML = `<label class="check"><input type="checkbox" id="p-${d.id}"${d.value ? ' checked' : ''}><span>${d.label}</span></label>`;
      }
      if (d.hint) el.appendChild($('span', { class: 'hint' }, d.hint));
      const inp = el.querySelector('input,select'), out = el.querySelector('output');
      const sync = () => {
        p[d.id] = d.type === 'check' ? inp.checked : readParam(d, inp.value);
        if (out) out.textContent = d.show ? d.show(p[d.id]) : d.log ? Lab.fmt(p[d.id], p[d.id] < 1 ? 3 : 2) : String(p[d.id]);
      };
      sync();
      inp.addEventListener(d.type === 'range' ? 'input' : 'change', () => { sync(); updateVisibility(); if (d.live) { if (model) { draw(); renderResults(); } } else markStale('Parameters changed.'); });
      fieldEls[d.id] = el; wb.place(d, el);
    });
    function updateVisibility() { cfg.params.forEach((d) => { if (d.when) fieldEls[d.id].hidden = !d.when(p); }); }
    updateVisibility();

    const trainBtn = $('button', { class: 'btn primary', type: 'button', id: 'train' });
    trainBtn.textContent = ACT;
    const auto = $('label', { class: 'check' }, `<input type="checkbox" id="auto"><span>Re-run automatically on every change</span>`);
    const status = $('div', { class: 'status', role: 'status' });
    wb.action.appendChild(trainBtn); wb.action.appendChild(auto); wb.action.appendChild(status);

    /* --- stage --- */
    const stage = $('div', { class: 'stage' });
    const plotCard = $('div', { class: 'panel plot-card' });
    const pw = $('div', { class: 'plot-wrap plot-fit' + (kind === 'regression' ? ' reg' : '') });
    const canvas = $('canvas', { role: 'img', 'aria-label': 'Plot of the data and what the model learned' });
    pw.appendChild(canvas); wb.plotArea.appendChild(pw);
    const legend = $('div', { class: 'legend' });
    const readout = $('div', { class: 'readout' }, kind === 'regression' ? 'Move over the plot to read the prediction at any x.' : 'Move over the plot to see what the model predicts at that point.');
    wb.finish(legend, readout);
    const results = wb.results;

    const view = { train: true, test: true, mistakes: true };
    function buildLegend() {
      const K = kind === 'regression' ? 0 : sets[st.dataset].k;
      let h = '';
      if (kind === 'regression') h += `<span class="sw"><span class="dot" style="background:var(--c0)"></span>training point</span><span class="sw"><span class="ring" style="border-color:var(--c1)"></span>test point</span><span class="sw"><span class="dot" style="background:var(--ink);height:3px;border-radius:2px;width:16px"></span>model</span>`;
      else for (let k = 0; k < K; k++) h += `<span class="sw"><span class="dot" style="background:var(--c${k})"></span>class ${Lab.CLASS_NAMES[k]}</span>`;
      h += `<label><input type="checkbox" id="v-train"${view.train ? ' checked' : ''}>training points</label><label><input type="checkbox" id="v-test"${view.test ? ' checked' : ''}>test points (rings)</label>`;
      if (kind !== 'regression') h += `<label><input type="checkbox" id="v-mistakes"${view.mistakes ? ' checked' : ''}>mark mistakes</label>`;
      legend.innerHTML = h;
      ['train', 'test', 'mistakes'].forEach((k) => { const e = legend.querySelector('#v-' + k); if (e) e.addEventListener('change', () => { view[k] = e.checked; draw(); }); });
    }

    /* --- data / model state --- */
    let data = null, model = null, K = 2, plot = null, base = null, trainMs = 0;
    function regenerate() {
      const r = Lab.rng(st.seed);
      const raw = kind === 'regression' ? genReg(st.dataset, st.n, st.noise, r) : sets[st.dataset].gen(st.n, st.noise, r);
      K = kind === 'regression' ? 0 : sets[st.dataset].k;
      data = split(raw.X, raw.y, st.test, Lab.rng(st.seed + 1));
      buildLegend();
      if (auto.querySelector('input').checked) { train(); return; }
      model = null; draw(); renderResults();
      setStatus('New data. Press ' + ACT + ' to fit the model.', true);
    }
    function setStatus(t, stale) { status.textContent = t; status.className = 'status' + (stale ? ' stale' : ''); }
    function markStale(msg) {
      if (auto.querySelector('input').checked) { train(); return; }
      setStatus(msg + ' Press ' + ACT + ' to see the effect.', true);
    }
    function train() {
      const t0 = performance.now();
      try {
        model = cfg.train(data.Xtr, data.ytr, Object.assign({}, p), { K, Xte: data.Xte, yte: data.yte, rng: Lab.rng(st.seed + 2), set: st.dataset, noise: st.noise, n: st.n, nTrain: data.Xtr.length });
      } catch (e) { console.error(e); model = null; setStatus('Training failed: ' + e.message, true); return; }
      trainMs = performance.now() - t0;
      draw(); renderResults();
      setStatus(`Trained on ${data.Xtr.length} points and tested on ${data.Xte.length} unseen points in ${Math.max(1, Math.round(trainMs))} ms.`, false);
    }
    trainBtn.addEventListener('click', train);
    auto.querySelector('input').addEventListener('change', (e) => { if (e.target.checked) train(); });

    /* --- drawing --- */
    function drawPoints(ctx, col) {
      const pt = (x, y, k, filled, wrong) => {
        const X = plot.sx(x), Y = plot.sy(y);
        ctx.beginPath(); ctx.arc(X, Y, filled ? 4.6 : 4.4, 0, 7);
        if (filled) { ctx.fillStyle = col.classes[k]; ctx.fill(); ctx.lineWidth = 1.2; ctx.strokeStyle = col.surface; ctx.stroke(); }
        else { ctx.lineWidth = 2.2; ctx.strokeStyle = col.classes[k]; ctx.stroke(); }
        if (wrong) { ctx.beginPath(); ctx.arc(X, Y, 8.2, 0, 7); ctx.lineWidth = 1.6; ctx.strokeStyle = col.bad; ctx.stroke(); }
      };
      if (kind === 'regression') {
        if (view.train) data.Xtr.forEach((x, i) => pt(x, data.ytr[i], 0, true, false));
        if (view.test) data.Xte.forEach((x, i) => pt(x, data.yte[i], 1, false, false));
      } else {
        const wrong = (x, y) => view.mistakes && model && model.predict(x) !== y;
        if (view.train) data.Xtr.forEach((x, i) => pt(x[0], x[1], data.ytr[i], true, wrong(x, data.ytr[i])));
        if (view.test) data.Xte.forEach((x, i) => pt(x[0], x[1], data.yte[i], false, wrong(x, data.yte[i])));
      }
    }
    function draw() {
      if (!plot) plot = new Plot(canvas, kind);
      const col = Lab.colors(), ctx = plot.ctx;
      ctx.clearRect(0, 0, plot.w, plot.h);
      ctx.fillStyle = col.plot; ctx.fillRect(0, 0, plot.w, plot.h);
      if (model && model.view) model.view(p);
      if (model && kind !== 'regression') paintRegions(plot, model, K, col);
      drawGrid(plot, col);
      if (model && model.overlay) model.overlay(ctx, plot, col, data, p);
      if (model && kind === 'regression') {
        ctx.save(); ctx.strokeStyle = col.ink; ctx.lineWidth = 2.4; ctx.beginPath();
        let started = false;
        for (let i = 0; i <= 400; i++) {
          const x = plot.dom.x0 + (i / 400) * (plot.dom.x1 - plot.dom.x0), y = model.predict(x);
          if (!isFinite(y)) { started = false; continue; }
          const Y = Math.max(-50, Math.min(plot.h + 50, plot.sy(y)));
          if (!started) { ctx.moveTo(plot.sx(x), Y); started = true; } else ctx.lineTo(plot.sx(x), Y);
        }
        ctx.stroke(); ctx.restore();
      }
      drawPoints(ctx, col);
      if (model && model.overlayTop) model.overlayTop(ctx, plot, col, data, p);
      base = document.createElement('canvas'); base.width = canvas.width; base.height = canvas.height;
      base.getContext('2d').drawImage(canvas, 0, 0);
    }
    function hover(ev) {
      if (!plot || !data) return;
      const rect = canvas.getBoundingClientRect();
      const px = ev.clientX - rect.left, py = ev.clientY - rect.top;
      const x = plot.ix(px), y = plot.iy(py);
      const ctx = plot.ctx;
      ctx.save(); ctx.setTransform(1, 0, 0, 1, 0, 0); ctx.drawImage(base, 0, 0); ctx.restore();
      if (!model) { readout.textContent = 'Train the model to see its predictions.'; return; }
      const col = Lab.colors();
      if (kind === 'regression') {
        const yh = model.predict(x);
        ctx.save(); ctx.strokeStyle = col.muted; ctx.setLineDash([3, 3]); ctx.beginPath(); ctx.moveTo(px, 0); ctx.lineTo(px, plot.h); ctx.stroke();
        if (isFinite(yh)) { ctx.setLineDash([]); ctx.fillStyle = col.accent; ctx.beginPath(); ctx.arc(px, plot.sy(yh), 5, 0, 7); ctx.fill(); }
        ctx.restore();
        readout.textContent = `x = ${Lab.fmt(x, 2)}  →  predicted y = ${Lab.fmt(yh, 3)}`;
      } else {
        const pr = model.proba ? model.proba([x, y]) : null, k = model.predict([x, y]);
        if (model.hoverOverlay) model.hoverOverlay(ctx, plot, col, [x, y], data, p);
        ctx.save(); ctx.strokeStyle = col.ink; ctx.lineWidth = 1.5; ctx.beginPath(); ctx.arc(px, py, 5, 0, 7); ctx.stroke(); ctx.restore();
        readout.textContent = `At (${Lab.fmt(x, 2)}, ${Lab.fmt(y, 2)}) the model says class ${Lab.CLASS_NAMES[k]}` + (pr ? ` (${Math.round(pr[k] * 100)}% sure)` : '');
      }
    }
    canvas.addEventListener('pointermove', hover);
    canvas.addEventListener('pointerdown', hover);
    canvas.addEventListener('pointerleave', () => { if (base) { const c = plot.ctx; c.save(); c.setTransform(1, 0, 0, 1, 0, 0); c.drawImage(base, 0, 0); c.restore(); } });

    /* --- results --- */
    function renderResults() {
      if (!model) { results.innerHTML = '<p class="status">No model yet. Press ' + ACT + '.</p>'; wb.tabify(renderResults); return; }
      let h = '<h3>Results</h3><div class="tiles">';
      if (kind === 'regression') {
        const tr = mse(model, data.Xtr, data.ytr), te = mse(model, data.Xte, data.yte), rr = r2(model, data.Xte, data.yte);
        h += `<div class="tile"><span class="k">Training error (MSE)</span><span class="v">${Lab.fmt(tr, 4)}</span><span class="s">on ${data.Xtr.length} points it learned from</span></div>`;
        h += `<div class="tile test"><span class="k">Test error (MSE)</span><span class="v">${Lab.fmt(te, 4)}</span><span class="s">on ${data.Xte.length} unseen points</span></div>`;
        h += `<div class="tile test"><span class="k">Test R² score</span><span class="v">${Lab.fmt(rr, 3)}</span><span class="s">1 is perfect, 0 is no better than the average</span></div>`;
        h += '</div>';
      } else {
        const tr = accuracy(model, data.Xtr, data.ytr), te = accuracy(model, data.Xte, data.yte);
        h += `<div class="tile"><span class="k">Training accuracy</span><span class="v">${(tr * 100).toFixed(1)}%</span><span class="s">on ${data.Xtr.length} points it learned from</span></div>`;
        h += `<div class="tile test"><span class="k">Test accuracy</span><span class="v">${(te * 100).toFixed(1)}%</span><span class="s">on ${data.Xte.length} unseen points</span></div>`;
        const gap = tr - te;
        h += `<div class="tile"><span class="k">Gap (train − test)</span><span class="v">${(gap * 100).toFixed(1)} pts</span><span class="s">${gap > 0.08 ? 'large gap: likely overfitting' : gap < -0.02 ? 'test did better by luck' : 'small gap: generalises well'}</span></div>`;
        h += '</div><div class="res-cols"><div class="box"><h3>Confusion matrix (test set)</h3><div class="scroll"><table class="cm"><tr><th>actual ↓ / predicted →</th>';
        for (let k = 0; k < K; k++) h += `<th><span class="cls" style="background:var(--c${k})"></span>${Lab.CLASS_NAMES[k]}</th>`;
        h += '<th>recall</th></tr>';
        const M = [...Array(K)].map(() => new Array(K).fill(0));
        data.Xte.forEach((x, i) => M[data.yte[i]][model.predict(x)]++);
        for (let a = 0; a < K; a++) {
          const row = M[a].reduce((s, v) => s + v, 0);
          h += `<tr><th><span class="cls" style="background:var(--c${a})"></span>${Lab.CLASS_NAMES[a]}</th>` + M[a].map((v, b) => `<td class="${a === b ? 'diag' : ''}">${v}</td>`).join('') + `<td>${row ? Math.round((100 * M[a][a]) / row) + '%' : '–'}</td></tr>`;
        }
        h += '<tr><th>precision</th>';
        for (let b = 0; b < K; b++) { const colSum = M.reduce((s, r) => s + r[b], 0); h += `<td>${colSum ? Math.round((100 * M[b][b]) / colSum) + '%' : '–'}</td>`; }
        h += '<td></td></tr></table></div><p>Diagonal cells are correct answers. Recall: of the real A points, how many did it find. Precision: of the points it called A, how many really were A.</p></div>';
        h += '<div class="box" id="extra"></div></div>';
      }
      if (kind === 'regression') h += '<div class="res-cols"><div class="box" id="extra"></div></div>';
      results.innerHTML = h;
      const extra = results.querySelector('#extra');
      let eh = '';
      if (model.info) eh += model.info();
      (model.charts || []).forEach((c, i) => { eh += `<h3>${c.title}</h3><canvas class="chart" id="chart-${i}"></canvas>` + (c.note ? `<p>${c.note}</p>` : ''); });
      extra.innerHTML = eh || '';
      wb.tabify(renderResults);
      (model.charts || []).forEach((c, i) => Lab.lineChart(results.querySelector('#chart-' + i), c));
      if (model.afterInfo) model.afterInfo(extra);
    }

    /* --- thumbnails, pager, resize --- */
    function thumbs() {
      const col = Lab.colors();
      allowed.forEach((key) => {
        const cv = document.querySelector('#set-' + key + ' canvas'), c = cv.getContext('2d');
        c.clearRect(0, 0, 144, 144); c.fillStyle = col.plot; c.fillRect(0, 0, 144, 144);
        const r = Lab.rng(11);
        if (kind === 'regression') {
          const d = genReg(key, 60, 0.15, r);
          d.X.forEach((x, i) => { c.fillStyle = col.classes[0]; c.beginPath(); c.arc((x + 1.1) / 2.2 * 144, 144 - (d.y[i] + 1.3) / 2.6 * 144, 4, 0, 7); c.fill(); });
        } else {
          const d = sets[key].gen(150, 0.12, r);
          d.X.forEach((x, i) => { c.fillStyle = col.classes[d.y[i]]; c.beginPath(); c.arc((x[0] + 1.15) / 2.3 * 144, 144 - (x[1] + 1.15) / 2.3 * 144, 4, 0, 7); c.fill(); });
        }
      });
    }
    const pager = document.getElementById('pager');
    if (pager && cfg.id) {
      const i = Lab.ALGOS.findIndex((a) => a.id === cfg.id), prev = Lab.ALGOS[i - 1], next = Lab.ALGOS[i + 1];
      pager.innerHTML = (prev ? `<a class="prev" href="${prev.id}.html"><span>← Previous · ${prev.num}</span>${prev.name}</a>` : `<a class="prev" href="index.html"><span>← Back</span>Module overview</a>`) +
        (next ? `<a class="next" href="${next.id}.html"><span>Next · ${next.num} →</span>${next.name}</a>` : `<a class="next" href="index.html"><span>Done →</span>Module overview</a>`);
    }
    let rt = null;
    window.addEventListener('resize', () => { clearTimeout(rt); rt = setTimeout(() => { if (plot) { plot.resize(); draw(); renderResults(); } }, 150); });
    const mq = window.matchMedia('(prefers-color-scheme: dark)');
    const retheme = () => { thumbs(); draw(); renderResults(); };
    if (mq.addEventListener) mq.addEventListener('change', retheme);
    new MutationObserver(retheme).observe(document.documentElement, { attributes: true, attributeFilter: ['data-theme'] });

    thumbs();
    const r0 = Lab.rng(st.seed);
    const raw0 = kind === 'regression' ? genReg(st.dataset, st.n, st.noise, r0) : sets[st.dataset].gen(st.n, st.noise, r0);
    K = kind === 'regression' ? 0 : sets[st.dataset].k;
    data = split(raw0.X, raw0.y, st.test, Lab.rng(st.seed + 1));
    buildLegend();
    train();
  };
})();
