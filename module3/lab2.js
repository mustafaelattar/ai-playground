/* Module 2 engine: unsupervised labs. Builds on lab.js (Lab.rng, Lab.Plot, Lab.drawGrid, Lab.lineChart ...).
   A page calls Lab.unsup({...}) with its datasets, parameters and a fit() function. */
(function () {
  'use strict';
  const Lab = window.Lab;
  const gauss = Lab.gauss;

  Lab.ALGOS2 = [
    { id: 'k-means', num: '2.1', name: 'k-Means clustering' },
    { id: 'hierarchical', num: '2.2', name: 'Hierarchical clustering' },
    { id: 'dbscan', num: '2.3', name: 'DBSCAN' },
    { id: 'gmm', num: '2.4', name: 'Gaussian mixtures (EM)' },
    { id: 'pca', num: '2.5', name: 'PCA' },
    { id: 'tsne', num: '2.6', name: 't-SNE' },
    { id: 'isolation-forest', num: '2.7', name: 'Isolation Forest' },
    { id: 'apriori', num: '2.8', name: 'Association rules (Apriori)' }
  ];

  /* ---------- 2D cluster shapes (y = hidden true group) ---------- */
  function blobsAt(centers, sds, n, s, r) {
    const X = [], y = [];
    for (let i = 0; i < n; i++) {
      const c = i % centers.length, sd = sds[c] * (0.6 + 1.6 * s);
      X.push([centers[c][0] + gauss(r) * sd, centers[c][1] + gauss(r) * sd]); y.push(c);
    }
    return { X, y };
  }
  Lab.CLUSTER_SETS = {
    three: { label: 'Three blobs', dim: 2, gen: (n, s, r) => blobsAt([[-0.5, -0.35], [0.5, -0.3], [0, 0.5]], [0.12, 0.12, 0.12], n, s, r) },
    five: { label: 'Five blobs', dim: 2, gen: (n, s, r) => blobsAt([[-0.6, 0.55], [0.6, 0.6], [0, 0], [-0.55, -0.6], [0.6, -0.55]], [0.1, 0.1, 0.1, 0.1, 0.1], n, s, r) },
    uneven: { label: 'Uneven sizes', dim: 2, gen(n, s, r) {
      const X = [], y = [];
      for (let i = 0; i < n; i++) {
        const u = r(), c = u < 0.6 ? 0 : u < 0.85 ? 1 : 2;
        const C = [[-0.35, 0], [0.55, 0.45], [0.55, -0.5]][c], sd = [0.28, 0.1, 0.07][c] * (0.6 + 1.4 * s);
        X.push([C[0] + gauss(r) * sd, C[1] + gauss(r) * sd]); y.push(c);
      }
      return { X, y };
    } },
    stretched: { label: 'Stretched blobs', dim: 2, gen(n, s, r) {
      const X = [], y = [];
      for (let i = 0; i < n; i++) {
        const c = i % 3, a = gauss(r) * 0.42, b = gauss(r) * (0.04 + 0.1 * s);
        const off = [-0.55, 0, 0.55][c];
        X.push([a * 0.8 + b * 0.6 + off * 0.3, a * 0.6 - b * 0.8 + off]); y.push(c);
      }
      return { X, y };
    } },
    moons: { label: 'Two moons', dim: 2, gen: (n, s, r) => Lab.CLASS_SETS.moons.gen(n, s * 0.6, r) },
    circles: { label: 'Circle in a ring', dim: 2, gen: (n, s, r) => Lab.CLASS_SETS.circles.gen(n, s * 0.6, r) },
    uniform: { label: 'No structure', dim: 2, gen(n, s, r) {
      const X = [], y = [];
      for (let i = 0; i < n; i++) { X.push([r() * 1.9 - 0.95, r() * 1.9 - 0.95]); y.push(0); }
      return { X, y };
    } }
  };

  /* ---------- 3D / high-dimensional shapes. y = group (int) or position along the shape (float) ---------- */
  Lab.SPACE_SETS = {
    blobs3d: { label: '3 blobs in 3D', dim: 3, color: 'group', gen(n, s, r) {
      const C = [[-0.5, -0.3, -0.3], [0.5, -0.2, 0.3], [0, 0.55, 0]], X = [], y = [];
      for (let i = 0; i < n; i++) { const c = i % 3, sd = 0.08 + 0.2 * s; X.push(C[c].map((v) => v + gauss(r) * sd)); y.push(c); }
      return { X, y };
    } },
    pancake: { label: 'Tilted pancake', dim: 3, color: 'ramp', gen(n, s, r) {
      const X = [], y = [];
      for (let i = 0; i < n; i++) {
        const a = gauss(r) * 0.5, b = gauss(r) * 0.22, c = gauss(r) * (0.02 + 0.12 * s);
        X.push([0.7 * a + 0.3 * b + 0.2 * c, 0.5 * a - 0.6 * b - 0.3 * c, 0.4 * a + 0.5 * b + 0.8 * c]); y.push(a);
      }
      return { X, y };
    } },
    cigar: { label: 'Cigar (one direction)', dim: 3, color: 'ramp', gen(n, s, r) {
      const X = [], y = [];
      for (let i = 0; i < n; i++) {
        const a = gauss(r) * 0.5, e = () => gauss(r) * (0.03 + 0.12 * s);
        X.push([0.6 * a + e(), 0.6 * a + e(), 0.4 * a + e()]); y.push(a);
      }
      return { X, y };
    } },
    roll: { label: 'Swiss roll', dim: 3, color: 'ramp', gen(n, s, r) {
      const X = [], y = [];
      for (let i = 0; i < n; i++) {
        const t = 1.5 * Math.PI * (1 + 2 * r()), h = r() * 2 - 1, e = () => gauss(r) * (0.01 + 0.08 * s);
        X.push([(t * Math.cos(t)) / 15 + e(), h * 0.75 + e(), (t * Math.sin(t)) / 15 + e()]); y.push(t);
      }
      return { X, y };
    } },
    hidim: { label: '5 groups in 10D', dim: 10, color: 'group', gen(n, s, r) {
      const rc = Lab.rng(99), C = [...Array(5)].map(() => [...Array(10)].map(() => gauss(rc) * 0.45)), X = [], y = [];
      for (let i = 0; i < n; i++) { const c = i % 5; X.push(C[c].map((v) => v + gauss(r) * (0.08 + 0.3 * s))); y.push(c); }
      return { X, y };
    } }
  };

  /* ---------- metrics ---------- */
  const d2 = (a, b) => { let s = 0; for (let i = 0; i < a.length; i++) s += (a[i] - b[i]) ** 2; return s; };
  Lab.d2 = d2;
  Lab.silhouette = function (X, L) {
    const ids = [...new Set(L.filter((v) => v >= 0))];
    if (ids.length < 2) return NaN;
    let tot = 0, cnt = 0;
    for (let i = 0; i < X.length; i++) {
      if (L[i] < 0) continue;
      const sum = {}, num = {};
      for (let j = 0; j < X.length; j++) { if (i === j || L[j] < 0) continue; const d = Math.sqrt(d2(X[i], X[j])); sum[L[j]] = (sum[L[j]] || 0) + d; num[L[j]] = (num[L[j]] || 0) + 1; }
      if (!num[L[i]]) continue;
      const a = sum[L[i]] / num[L[i]];
      let b = Infinity;
      for (const k of ids) if (k !== L[i] && num[k]) b = Math.min(b, sum[k] / num[k]);
      if (!isFinite(b)) continue;
      tot += (b - a) / Math.max(a, b); cnt++;
    }
    return cnt ? tot / cnt : NaN;
  };
  Lab.ari = function (A, B) {
    const n = A.length, t = {}, ra = {}, rb = {};
    for (let i = 0; i < n; i++) { const k = A[i] + '|' + B[i]; t[k] = (t[k] || 0) + 1; ra[A[i]] = (ra[A[i]] || 0) + 1; rb[B[i]] = (rb[B[i]] || 0) + 1; }
    const c2 = (x) => (x * (x - 1)) / 2;
    let sij = 0, sa = 0, sb = 0;
    for (const k in t) sij += c2(t[k]);
    for (const k in ra) sa += c2(ra[k]);
    for (const k in rb) sb += c2(rb[k]);
    const exp = (sa * sb) / c2(n), max = (sa + sb) / 2;
    return max - exp === 0 ? (sij === exp ? 1 : 0) : (sij - exp) / (max - exp);
  };

  /* ---------- 3D view ---------- */
  function View3(canvas, onChange) {
    this.c = canvas; this.yaw = 0.7; this.pitch = 0.35; this.onChange = onChange;
    let drag = null;
    canvas.classList.add('rot');
    canvas.addEventListener('pointerdown', (e) => { drag = [e.clientX, e.clientY]; canvas.setPointerCapture(e.pointerId); });
    canvas.addEventListener('pointermove', (e) => {
      if (!drag) return;
      this.yaw += (e.clientX - drag[0]) * 0.01; this.pitch = Math.max(-1.4, Math.min(1.4, this.pitch + (e.clientY - drag[1]) * 0.01));
      drag = [e.clientX, e.clientY]; this.onChange();
    });
    canvas.addEventListener('pointerup', () => { drag = null; });
    canvas.addEventListener('pointercancel', () => { drag = null; });
  }
  View3.prototype.size = function () {
    const fb = Lab.fitBox(this.c);
    const w = fb ? Math.max(180, Math.min(fb.w, fb.h)) : Math.max(200, this.c.parentNode.clientWidth), h = w, dpr = window.devicePixelRatio || 1;
    if (fb) this.c.style.width = w + 'px';
    this.c.width = Math.round(w * dpr); this.c.height = Math.round(h * dpr); this.c.style.height = h + 'px';
    this.w = w; this.h = h; this.ctx = this.c.getContext('2d'); this.ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  };
  View3.prototype.proj = function (p) {
    const cy = Math.cos(this.yaw), sy = Math.sin(this.yaw), cp = Math.cos(this.pitch), sp = Math.sin(this.pitch);
    const x = p[0] * cy - p[2] * sy, z = p[0] * sy + p[2] * cy;
    const y = p[1] * cp - z * sp, depth = p[1] * sp + z * cp;
    const s = this.w / 3.1;
    return [this.w / 2 + x * s, this.h / 2 - y * s, depth];
  };
  View3.prototype.frame = function (col) {
    const ctx = this.ctx;
    ctx.fillStyle = col.plot; ctx.fillRect(0, 0, this.w, this.h);
    ctx.save(); ctx.strokeStyle = col.grid; ctx.lineWidth = 1;
    const e = 1.1, cs = [];
    for (const a of [-e, e]) for (const b of [-e, e]) for (const c of [-e, e]) cs.push([a, b, c]);
    for (let i = 0; i < 8; i++) for (let j = i + 1; j < 8; j++) {
      const diff = cs[i].filter((v, k) => v !== cs[j][k]).length;
      if (diff !== 1) continue;
      const p = this.proj(cs[i]), q = this.proj(cs[j]);
      ctx.beginPath(); ctx.moveTo(p[0], p[1]); ctx.lineTo(q[0], q[1]); ctx.stroke();
    }
    ctx.fillStyle = col.muted; ctx.font = '600 12px "IBM Plex Sans", sans-serif';
    [['x₁', [1.25, -e, -e]], ['x₂', [-e, 1.25, -e]], ['x₃', [-e, -e, 1.25]]].forEach(([t, p]) => { const q = this.proj(p); ctx.fillText(t, q[0] - 6, q[1] + 4); });
    ctx.restore();
  };

  /* colour for a point: group id or a ramp value */
  Lab.rampColor = function (t) { // t in 0..1, teal -> violet -> orange
    const a = [18, 124, 144], b = [122, 77, 208], c = [212, 98, 26];
    const m = (u, v, k) => u.map((x, i) => Math.round(x + (v[i] - x) * k));
    const q = t < 0.5 ? m(a, b, t * 2) : m(b, c, (t - 0.5) * 2);
    return `rgb(${q[0]},${q[1]},${q[2]})`;
  };
  Lab.pointColors = function (y, mode, col) {
    if (mode === 'ramp') { const lo = Math.min(...y), hi = Math.max(...y); return y.map((v) => Lab.rampColor((v - lo) / (hi - lo || 1))); }
    return y.map((v) => (v < 0 ? col.noise : col.k[v % 8]));
  };
  Lab.draw3 = function (view, X, colors, col, opts) {
    opts = opts || {};
    const pts = X.map((p, i) => { const q = view.proj(p); return [q[0], q[1], q[2], i]; }).sort((a, b) => a[2] - b[2]);
    const ctx = view.ctx;
    pts.forEach(([x, y, z, i]) => {
      ctx.globalAlpha = 0.55 + 0.45 * Math.max(0, Math.min(1, (z + 1.5) / 3));
      ctx.beginPath(); ctx.arc(x, y, opts.hollow && opts.hollow[i] ? 3.8 : 4, 0, 7);
      if (opts.hollow && opts.hollow[i]) { ctx.lineWidth = 1.8; ctx.strokeStyle = colors[i]; ctx.stroke(); }
      else { ctx.fillStyle = colors[i]; ctx.fill(); }
    });
    ctx.globalAlpha = 1;
  };

  /* fit a 2D canvas to its box */
  Lab.fitCanvas = function (cv, aspect) {
    const fb = Lab.fitBox(cv), a = aspect || 1;
    let w = Math.max(200, cv.parentNode.clientWidth), h = Math.round(w * a);
    if (fb) { w = Math.max(180, Math.min(fb.w, fb.h / a)); h = Math.round(w * a); w = Math.round(w); cv.style.width = w + 'px'; }
    const dpr = window.devicePixelRatio || 1;
    cv.width = Math.round(w * dpr); cv.height = Math.round(h * dpr); cv.style.height = h + 'px';
    const ctx = cv.getContext('2d'); ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    return { ctx, w, h };
  };

  const $ = (tag, attrs, html) => { const e = document.createElement(tag); if (attrs) for (const k in attrs) e.setAttribute(k, attrs[k]); if (html !== undefined) e.innerHTML = html; return e; };

  function colorsAll() {
    const c = Lab.colors();
    c.k = [0, 1, 2, 3, 4, 5, 6, 7].map((i) => Lab.cssVar('--k' + i));
    c.krgb = c.k.map(Lab.hexRgb);
    c.noise = Lab.cssVar('--noise');
    return c;
  }
  Lab.colorsAll = colorsAll;

  /* ================= page builder ================= */
  Lab.unsup = function (cfg) {
    const sets = cfg.sets, allowed = Object.keys(sets);
    const st = Object.assign({ dataset: allowed[0], n: 200, noise: 0.3, test: 0.3, seed: 7 }, cfg.defaults || {});
    const root = document.getElementById('lab');
    const dim = () => sets[st.dataset].dim;
    const wb = Lab.workbench(cfg, 'clusterer');
    const ACT = wb.fam.action;
    cfg.trainWord = ACT;

    /* --- step 1 --- */
    const setGrid = $('div', { class: 'sets', role: 'group', 'aria-label': 'Dataset shape' });
    allowed.forEach((key) => {
      const b = $('button', { class: 'set-btn', type: 'button', id: 'set-' + key, 'aria-pressed': String(key === st.dataset) });
      b.appendChild($('canvas', { width: 144, height: 144, 'aria-hidden': 'true' })); b.appendChild($('span', null, sets[key].label));
      b.title = sets[key].label; b.setAttribute('aria-label', sets[key].label);
      b.addEventListener('click', () => { st.dataset = key; wb.setName(sets[key].label); setGrid.querySelectorAll('.set-btn').forEach((x) => x.setAttribute('aria-pressed', String(x === b))); regenerate(); });
      setGrid.appendChild(b);
    });
    wb.setName(sets[st.dataset].label);
    if (allowed.length > 1) wb.dataRow.appendChild(setGrid);
    const df = cfg.dataFields || {};
    const hideDF = df.hide || [];
    [
      { id: 'n', label: df.n || 'Number of points', short: df.n ? df.n.replace(/^Number of /, '').replace(/^./, (c) => c.toUpperCase()).replace(/ \(.*\)$/, '') : 'Points', min: df.nMin || 50, max: df.nMax || 400, step: 10, fmt: (v) => v },
      { id: 'noise', label: df.noise || 'Noise', short: df.noise ? ({ 'Spread within each kind': 'Spread', 'Random extra items': 'Random items', 'Share of outliers in the data': 'Outliers' }[df.noise] || df.noise) : 'Noise', min: 0, max: df.noiseMax || 1, step: 0.05, fmt: (v) => Math.round(v * 100) + '%', hint: df.noiseHint || 'More noise makes the groups spread out and overlap.' },
      { id: 'test', label: 'Held out for testing', short: 'Test share', min: 0.1, max: 0.5, step: 0.05, fmt: (v) => Math.round(v * 100) + '%', hint: df.testHint || 'Found patterns are checked on these unseen points.' }
    ].forEach((f) => {
      if (hideDF.includes(f.id)) return;
      if (df[f.id + 'Short']) f.short = df[f.id + 'Short'];
      if (df[f.id + 'Fmt']) f.fmt = df[f.id + 'Fmt'];
      if (df[f.id + 'Step']) f.step = df[f.id + 'Step'];
      const el = $('div', { class: 'field' });
      el.innerHTML = `<div class="field-top"><label for="d-${f.id}" title="${f.label}">${f.short || f.label}</label><output></output></div><input type="range" id="d-${f.id}" min="${f.min}" max="${f.max}" step="${f.step}" value="${st[f.id]}">`;
      if (f.hint) el.title = f.hint;
      const inp = el.querySelector('input'), out = el.querySelector('output');
      out.textContent = f.fmt(st[f.id]);
      inp.addEventListener('input', () => { st[f.id] = +inp.value; out.textContent = f.fmt(st[f.id]); regenerate(); });
      wb.dataRow.appendChild(el);
    });
    const reseed = $('button', { class: 'btn', type: 'button', id: 'reseed', title: 'Draw a new random sample of the same kind' }, '↻ New sample');
    reseed.addEventListener('click', () => { st.seed = Math.floor(Math.random() * 1e9); regenerate(); });
    if (!df.noReseed) wb.data.querySelector('.wb-data-h').appendChild(reseed);

    /* --- step 2 --- */
    const p = {}, fieldEls = {}, setters = {};
    const api = {};
    cfg.params.forEach((d) => {
      const el = $('div', { class: 'field' });
      if (d.type === 'range') el.innerHTML = `<div class="field-top"><label for="p-${d.id}">${d.label}</label><output></output></div><input type="range" id="p-${d.id}" min="${d.min}" max="${d.max}" step="${d.step}" value="${d.value}">`;
      else if (d.type === 'select') el.innerHTML = `<label for="p-${d.id}">${d.label}</label><select id="p-${d.id}">${d.options.map((o) => `<option value="${o[0]}"${o[0] === d.value ? ' selected' : ''}>${o[1]}</option>`).join('')}</select>`;
      else if (d.type === 'text') el.innerHTML = `<label for="p-${d.id}">${d.label}</label><textarea id="p-${d.id}" rows="${d.rows || 3}" spellcheck="false"></textarea>`;
      else if (d.type === 'grid') { const k = d.size || 3; el.innerHTML = `<label>${d.label}</label><div class="kgrid" style="grid-template-columns:repeat(${k},1fr)">${d.value.map((v, i) => `<input type="number" step="${d.step || 0.1}" aria-label="${d.label} cell ${i + 1}" value="${v}">`).join('')}</div>`; }
      else el.innerHTML = `<label class="check"><input type="checkbox" id="p-${d.id}"${d.value ? ' checked' : ''}><span>${d.label}</span></label>`;
      if (d.type === 'text') el.querySelector('textarea').value = d.value;
      if (d.hint) el.appendChild($('span', { class: 'hint' }, d.hint));
      const inp = el.querySelector('input,select,textarea'), out = el.querySelector('output');
      const cells = d.type === 'grid' ? [...el.querySelectorAll('input')] : null;
      const sync = () => {
        p[d.id] = d.type === 'grid' ? cells.map((c) => +c.value || 0) : d.type === 'check' ? inp.checked : d.type === 'range' ? (d.log ? Math.pow(10, +inp.value) : +inp.value) : inp.value;
        if (out) out.textContent = d.show ? d.show(p[d.id]) : d.log ? Lab.fmt(p[d.id], p[d.id] < 1 ? 3 : 2) : String(p[d.id]);
      };
      sync();
      const onChange = () => { sync(); vis(); if (d.onChange) d.onChange(p[d.id], api); if (d.live) { if (model) { drawAll(); renderResults(); } } else markStale('Parameters changed.'); };
      setters[d.id] = (v) => { if (d.type === 'grid') cells.forEach((c, i) => { c.value = +Number(v[i]).toFixed(3); }); else if (d.type === 'check') inp.checked = !!v; else inp.value = d.type === 'range' && d.log ? Math.log10(v) : v; sync(); vis(); };
      (cells || [inp]).forEach((c) => c.addEventListener(d.type === 'range' || d.type === 'text' || d.type === 'grid' ? 'input' : 'change', onChange));
      fieldEls[d.id] = el; wb.place(d, el);
    });
    const vis = () => cfg.params.forEach((d) => { if (d.when) fieldEls[d.id].hidden = !d.when(p, st); });
    vis();

    /* --- step 3 --- */
    const trainBtn = $('button', { class: 'btn primary', type: 'button', id: 'train' });
    trainBtn.textContent = ACT;
    const auto = $('label', { class: 'check' }, `<input type="checkbox" id="auto"><span>Re-run automatically on every change</span>`);
    const status = $('div', { class: 'status', role: 'status' });
    wb.action.appendChild(trainBtn); wb.action.appendChild(auto); wb.action.appendChild(status);
    if (cfg.auto) auto.querySelector('input').checked = true;
    if (cfg.noAuto) auto.hidden = true;

    /* --- stage --- */
    const views = $('div', { class: 'views' });
    const v1 = $('div'), v2 = $('div');
    const t1 = $('div', { class: 'vt' }), t2 = $('div', { class: 'vt' });
    const c1wrap = $('div', { class: 'plot-fit', style: 'position:relative' }), c2wrap = $('div', { class: 'plot-fit', style: 'position:relative' });
    const c1 = $('canvas', { role: 'img', 'aria-label': 'Main view of the data' }), c2 = $('canvas', { role: 'img', 'aria-label': 'Second view' });
    c1wrap.appendChild(c1); c2wrap.appendChild(c2);
    v1.appendChild(t1); v1.appendChild(c1wrap); v2.appendChild(t2); v2.appendChild(c2wrap);
    views.appendChild(v1); views.appendChild(v2); wb.plotArea.appendChild(views);
    const legend = $('div', { class: 'legend' }), readout = $('div', { class: 'readout' });
    wb.finish(legend, readout);
    const results = wb.results;

    const view = { truth: false, train: true, test: true };
    let data = null, model = null, plot = null, v3 = null, base = null, trainMs = 0;

    function buildLegend() {
      let h = '';
      if (cfg.legend) h += cfg.legend(st, p);
      else if (dim() === 2) h += (cfg.legendExtra ? cfg.legendExtra(st, p, model) : '') + `<label><input type="checkbox" id="v-truth"${view.truth ? ' checked' : ''}>${cfg.truthLabel || 'colour by the hidden true groups'}</label><label><input type="checkbox" id="v-train" checked>training points</label><label><input type="checkbox" id="v-test" checked>test points (rings)</label>`;
      legend.innerHTML = h;
      [['truth', 'v-truth'], ['train', 'v-train'], ['test', 'v-test']].forEach(([k, id]) => { const e = legend.querySelector('#' + id); if (e) { e.checked = view[k]; e.addEventListener('change', () => { view[k] = e.checked; drawAll(); }); } });
    }
    function split(X, y, frac, r) {
      const idx = Lab.shuffle(X.map((_, i) => i), r), nt = Math.max(1, Math.round(X.length * frac));
      const te = idx.slice(0, nt), tr = idx.slice(nt);
      return { Xtr: tr.map((i) => X[i]), ytr: tr.map((i) => y[i]), Xte: te.map((i) => X[i]), yte: te.map((i) => y[i]), set: sets[st.dataset], key: st.dataset };
    }
    function makeData() {
      const raw = sets[st.dataset].gen(st.n, st.noise, Lab.rng(st.seed));
      data = split(raw.X, raw.y, st.test, Lab.rng(st.seed + 1));
    }
    function setStatus(t, stale) { status.textContent = t; status.className = 'status' + (stale ? ' stale' : ''); }
    function markStale(msg) { if (auto.querySelector('input').checked) { train(); return; } setStatus(msg + ' Press ' + (cfg.trainWord || 'Train & test') + ' to see the effect.', true); }
    function regenerate() {
      makeData(); vis(); buildLegend();
      if (auto.querySelector('input').checked) { train(); return; }
      model = null; layout(); drawAll(); renderResults();
      setStatus('New data. Press ' + (cfg.trainWord || 'Train & test') + ' to run the method.', true);
    }
    function train() {
      if (cfg.slow && !train.now) { setStatus(cfg.slowText || 'Training in your browser…', false); trainBtn.disabled = true; setTimeout(() => { train.now = true; try { train(); } finally { train.now = false; trainBtn.disabled = false; } }, 30); return; }
      const t0 = performance.now();
      try { model = cfg.fit(data.Xtr, Object.assign({}, p), { Xte: data.Xte, yte: data.yte, ytr: data.ytr, rng: Lab.rng(st.seed + 2), set: sets[st.dataset], key: st.dataset, n: st.n, noise: st.noise, seed: st.seed, api }); }
      catch (e) { console.error(e); model = null; setStatus('Training failed: ' + e.message, true); return; }
      trainMs = performance.now() - t0;
      layout(); drawAll(); renderResults();
      setStatus((cfg.statusText ? cfg.statusText(data, model) : `Fitted on ${data.Xtr.length} points, then checked on ${data.Xte.length} unseen points`) + ` in ${Math.max(1, Math.round(trainMs))} ms.`, false);
    }
    trainBtn.addEventListener('click', train);
    auto.querySelector('input').addEventListener('change', (e) => { if (e.target.checked) train(); });

    /* --- layout: which canvases show --- */
    function layout() {
      const second = model && model.second ? model.second : cfg.second ? cfg.second(data, p) : null;
      v2.hidden = !second;
      t2.textContent = second ? second.title : '';
      t1.textContent = cfg.mainTitle ? cfg.mainTitle(data, p, model) : dim() === 2 ? 'The data (x₁, x₂)' : dim() === 3 ? 'The data in 3D (drag to rotate)' : `The data: ${dim()} dimensions, first 3 shown (drag to rotate)`;
      views.style.gridTemplateColumns = second ? '' : 'minmax(0, 1fr)';
      if (!document.body.classList.contains('wb')) { c1wrap.style.maxWidth = second ? '' : '640px'; c1wrap.style.margin = second ? '' : '0 auto'; c1wrap.style.width = '100%'; }
      views.classList.toggle('two', !!second);
      if (cfg.mainKind === 'custom') plot = null;
      else if (dim() === 2) { v3 = null; plot = new Lab.Plot(c1, 'classification'); c1.classList.remove('rot'); }
      else { plot = null; if (!v3 || v3.c !== c1) v3 = new View3(c1, () => drawAll()); v3.size(); }
    }

    /* --- drawing --- */
    function paintClusters(col) {
      const R = 100, D = plot.dom, off = document.createElement('canvas'); off.width = R; off.height = R;
      const octx = off.getContext('2d'), img = octx.createImageData(R, R), bg = Lab.hexRgb(col.plot);
      for (let j = 0; j < R; j++) for (let i = 0; i < R; i++) {
        const x = [D.x0 + ((i + 0.5) / R) * (D.x1 - D.x0), D.y1 - ((j + 0.5) / R) * (D.y1 - D.y0)];
        let rgb = bg, a = 0;
        if (model.soft) { const pr = model.soft(x); rgb = [0, 0, 0]; pr.forEach((v, k) => { const c = col.krgb[k % 8]; rgb = rgb.map((u, m) => u + v * c[m]); }); a = 0.14 + 0.3 * Math.max(...pr); }
        else { const k = model.assign(x); if (k >= 0) { rgb = col.krgb[k % 8]; a = 0.24; } }
        const o = (j * R + i) * 4;
        for (let m = 0; m < 3; m++) img.data[o + m] = bg[m] * (1 - a) + rgb[m] * a;
        img.data[o + 3] = 255;
      }
      octx.putImageData(img, 0, 0);
      plot.ctx.save(); plot.ctx.imageSmoothingEnabled = model.smooth !== false; plot.ctx.drawImage(off, 0, 0, plot.w, plot.h); plot.ctx.restore();
    }
    function drawMain(col) {
      if (cfg.mainKind === 'custom') { const g = Lab.fitCanvas(c1, cfg.mainAspect || 1); g.ctx.fillStyle = col.plot; g.ctx.fillRect(0, 0, g.w, g.h); if (cfg.drawMain) cfg.drawMain(g, col, data, p, model); return; }
      if (dim() === 2) {
        const ctx = plot.ctx;
        ctx.fillStyle = col.plot; ctx.fillRect(0, 0, plot.w, plot.h);
        if (model && model.assign && model.paint !== false) paintClusters(col);
        if (model && model.underlay) model.underlay(ctx, plot, col, data, p);
        Lab.drawGrid(plot, col);
        if (model && model.overlay) model.overlay(ctx, plot, col, data, p);
        const trC = view.truth || !model || !model.labels ? data.ytr.map((v) => col.k[v % 8]) : model.labels.map((v) => (v < 0 ? col.noise : col.k[v % 8]));
        const teL = model && model.assign && !view.truth ? data.Xte.map((x) => model.assign(x)) : null;
        const teC = teL ? teL.map((v) => (v < 0 ? col.noise : col.k[v % 8])) : data.yte.map((v) => col.k[v % 8]);
        const pt = (x, c, filled, noise, big) => {
          const X = plot.sx(x[0]), Y = plot.sy(x[1]), r = big ? 6 : 4.4;
          if (noise && !view.truth) { ctx.strokeStyle = col.noise; ctx.lineWidth = 1.8; ctx.beginPath(); ctx.moveTo(X - 3.5, Y - 3.5); ctx.lineTo(X + 3.5, Y + 3.5); ctx.moveTo(X + 3.5, Y - 3.5); ctx.lineTo(X - 3.5, Y + 3.5); ctx.stroke(); return; }
          ctx.beginPath(); ctx.arc(X, Y, r, 0, 7);
          if (filled) { ctx.fillStyle = c; ctx.fill(); ctx.lineWidth = 1.1; ctx.strokeStyle = col.surface; ctx.stroke(); }
          else { ctx.lineWidth = 2.2; ctx.strokeStyle = c; ctx.stroke(); }
        };
        const big = model && model.bigPoints ? model.bigPoints : null;
        if (view.train) data.Xtr.forEach((x, i) => pt(x, trC[i], true, model && model.labels && model.labels[i] < 0 && !view.truth, big && big[i]));
        if (view.test) data.Xte.forEach((x, i) => pt(x, teC[i], false, teL && teL[i] < 0, false));
        if (model && model.overlayTop) model.overlayTop(ctx, plot, col, data, p);
      } else {
        v3.frame(col);
        const all = data.Xtr.concat(data.Xte), y = data.ytr.concat(data.yte);
        const colors = Lab.pointColors(y, sets[st.dataset].color, col);
        if (model && model.under3) model.under3(v3, col, data, p);
        Lab.draw3(v3, all, colors, col, { hollow: all.map((_, i) => i >= data.Xtr.length) });
        if (model && model.over3) model.over3(v3, col, data, p);
      }
    }
    function drawSecond(col) {
      if (v2.hidden || !model) return;
      const sec = model.second;
      const g = Lab.fitCanvas(c2, sec.aspect || 1);
      g.ctx.fillStyle = col.plot; g.ctx.fillRect(0, 0, g.w, g.h);
      sec.draw(g, col, data, p);
    }
    function drawAll() {
      const col = colorsAll();
      if (dim() === 2 && !plot && cfg.mainKind !== 'custom') layout();
      if (dim() !== 2 && !v3 && cfg.mainKind !== 'custom') layout();
      drawMain(col); drawSecond(col);
      if (plot) { base = document.createElement('canvas'); base.width = c1.width; base.height = c1.height; base.getContext('2d').drawImage(c1, 0, 0); }
      readout.textContent = cfg.readout ? cfg.readout(dim(), model) : dim() === 2 ? 'Move over the plot to see which cluster each spot belongs to.' : dim() > 2 ? 'Drag the 3D view to rotate it. Rings are test points.' : '';
    }
    c1.addEventListener('pointermove', (ev) => {
      if (!plot || !model || !base) return;
      const rect = c1.getBoundingClientRect(), px = ev.clientX - rect.left, py = ev.clientY - rect.top, x = [plot.ix(px), plot.iy(py)];
      const ctx = plot.ctx; ctx.save(); ctx.setTransform(1, 0, 0, 1, 0, 0); ctx.drawImage(base, 0, 0); ctx.restore();
      const col = colorsAll();
      if (model.hoverOverlay) model.hoverOverlay(ctx, plot, col, x, data, p);
      ctx.save(); ctx.strokeStyle = col.ink; ctx.lineWidth = 1.5; ctx.beginPath(); ctx.arc(px, py, 5, 0, 7); ctx.stroke(); ctx.restore();
      if (model.hoverText) readout.textContent = model.hoverText(x);
      else if (model.assign) { const k = model.assign(x); readout.textContent = `At (${Lab.fmt(x[0], 2)}, ${Lab.fmt(x[1], 2)}): ` + (k < 0 ? 'no cluster (noise)' : `cluster ${k + 1}`); }
    });
    c1.addEventListener('pointerleave', () => { if (plot && base) { const c = plot.ctx; c.save(); c.setTransform(1, 0, 0, 1, 0, 0); c.drawImage(base, 0, 0); c.restore(); } });

    /* --- results --- */
    function renderResults() {
      if (!model) { results.innerHTML = '<p class="status">Nothing fitted yet. Press ' + ACT + '.</p>'; wb.tabify(renderResults); return; }
      let h = '';
      if (model.results) h += model.results(data, p);
      else {
        const trL = model.labels, teL = data.Xte.map((x) => model.assign(x));
        const k = new Set(trL.filter((v) => v >= 0)).size, noise = trL.filter((v) => v < 0).length;
        const sTr = Lab.silhouette(data.Xtr, trL), sTe = Lab.silhouette(data.Xte, teL);
        const aTr = Lab.ari(data.ytr, trL), aTe = Lab.ari(data.yte, teL);
        const one = new Set(data.ytr).size === 1;
        h += `<div class="tiles"><div class="tile"><span class="k">Clusters found</span><span class="v">${k}</span><span class="s">${noise ? noise + ' training points left as noise' : 'every training point was assigned'}</span></div>`;
        h += `<div class="tile"><span class="k">Silhouette, training</span><span class="v">${isFinite(sTr) ? Lab.fmt(sTr, 2) : '–'}</span><span class="s">−1 to 1: are clusters tight and apart?</span></div>`;
        h += `<div class="tile test"><span class="k">Silhouette, test</span><span class="v">${isFinite(sTe) ? Lab.fmt(sTe, 2) : '–'}</span><span class="s">same score on ${data.Xte.length} unseen points</span></div>`;
        h += `<div class="tile test"><span class="k">Match with true groups (test)</span><span class="v">${one ? '–' : Lab.fmt(aTe, 2)}</span><span class="s">${one ? 'this data has no true groups' : `adjusted Rand index; 1 = perfect, 0 = random. Training: ${Lab.fmt(aTr, 2)}`}</span></div></div>`;
        h += `<p class="status">The method never saw the true groups. Tick "colour by the hidden true groups" under the plot to compare.</p>`;
      }
      h += '<div class="res-cols"><div class="box" id="extra"></div></div>';
      results.innerHTML = h;
      const extra = results.querySelector('#extra');
      let eh = model.info ? model.info(data, p) : '';
      (model.charts || []).forEach((c, i) => { eh += `<h3>${c.title}</h3><canvas class="chart" id="chart-${i}"></canvas>` + (c.note ? `<p>${c.note}</p>` : ''); });
      extra.innerHTML = eh || '';
      wb.tabify(renderResults);
      (model.charts || []).forEach((c, i) => Lab.lineChart(results.querySelector('#chart-' + i), c));
      if (model.afterInfo) model.afterInfo(extra);
    }

    /* --- thumbnails, pager, resize, theme --- */
    function thumbs() {
      const col = colorsAll();
      allowed.forEach((key) => {
        const cv = document.querySelector('#set-' + key + ' canvas'); if (!cv) return; const c = cv.getContext('2d'), S = sets[key];
        c.setTransform(1, 0, 0, 1, 0, 0); c.fillStyle = col.plot; c.fillRect(0, 0, 144, 144);
        if (S.thumb) { S.thumb(c, col); return; }
        const d = S.gen(150, 0.15, Lab.rng(11));
        if (S.dim === 2) d.X.forEach((x, i) => { c.fillStyle = col.k[d.y[i] % 8]; c.beginPath(); c.arc((x[0] + 1.15) / 2.3 * 144, 144 - (x[1] + 1.15) / 2.3 * 144, 4, 0, 7); c.fill(); });
        else {
          const tv = { w: 144, h: 144, yaw: 0.7, pitch: 0.35, proj: View3.prototype.proj, ctx: c };
          const cols = Lab.pointColors(d.y, S.color, col);
          d.X.map((x, i) => [tv.proj(x), i]).sort((a, b) => a[0][2] - b[0][2]).forEach(([q, i]) => { c.fillStyle = cols[i]; c.beginPath(); c.arc(q[0], q[1], 3.6, 0, 7); c.fill(); });
        }
      });
    }
    const pager = document.getElementById('pager');
    if (pager && cfg.id) {
      const L = Lab.ALGOS2, i = L.findIndex((a) => a.id === cfg.id), prev = L[i - 1], next = L[i + 1];
      pager.innerHTML = (prev ? `<a class="prev" href="${prev.id}.html"><span>← Previous · ${prev.num}</span>${prev.name}</a>` : `<a class="prev" href="index.html"><span>← Back</span>Module overview</a>`) +
        (next ? `<a class="next" href="${next.id}.html"><span>Next · ${next.num} →</span>${next.name}</a>` : `<a class="next" href="index.html"><span>Done →</span>Module overview</a>`);
    }
    let rt = null;
    window.addEventListener('resize', () => { clearTimeout(rt); rt = setTimeout(() => { layout(); drawAll(); renderResults(); }, 150); });
    const retheme = () => { thumbs(); drawAll(); renderResults(); };
    const mq = window.matchMedia('(prefers-color-scheme: dark)');
    if (mq.addEventListener) mq.addEventListener('change', retheme);
    new MutationObserver(retheme).observe(document.documentElement, { attributes: true, attributeFilter: ['data-theme'] });

    /* custom pointer interaction on the main and second views */
    if (cfg.pointer) [[c1, 'main'], [c2, 'second']].forEach(([cv, which]) => {
      ['pointerdown', 'pointermove', 'pointerup', 'pointerleave'].forEach((type) => cv.addEventListener(type, (ev) => {
        const r = cv.getBoundingClientRect();
        if (type === 'pointerdown') { try { cv.setPointerCapture(ev.pointerId); } catch (e) {} }
        const res = cfg.pointer(type, { view: which, x: ev.clientX - r.left, y: ev.clientY - r.top, w: r.width, h: r.height, down: ev.buttons > 0 || type === 'pointerdown', ev }, api);
        if (res === 'redraw') drawAll(); else if (res === 'results') { drawAll(); renderResults(); } else if (res === 'train') train();
        if (res) ev.preventDefault();
      }));
      cv.style.touchAction = 'none';
    });
    Object.assign(api, { p, st, c1, c2, redraw: drawAll, results: renderResults, train, setStatus, markStale,
      setParam(id, v) { if (setters[id]) setters[id](v); } });
    Object.defineProperties(api, { model: { get: () => model, configurable: true }, data: { get: () => data, configurable: true } });
    thumbs(); makeData(); vis(); buildLegend(); train();
    return api;
  };
})();
