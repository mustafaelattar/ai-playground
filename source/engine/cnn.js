/* Small convolutional-network library for the Module 4 labs. Runs in the browser, no dependencies.
   A network is a list of layers; each layer reads the output of earlier layers (by index; 0 = the input),
   so skip connections (ResNet) and concatenations (U-Net) work. Tensors are { c, h, w, d: Float32Array }. */
(function () {
  'use strict';
  const Lab = window.Lab;
  const T = (c, h, w) => ({ c, h, w, d: new Float32Array(c * h * w) });
  const gauss = (r) => Math.sqrt(-2 * Math.log(r() + 1e-12)) * Math.cos(2 * Math.PI * r());

  /* spec items: ['conv', outC, k, stride?], ['relu'], ['pool'], ['avgpool'], ['up'], ['add', fromIdx], ['concat', fromIdx], ['dense', out], ['gap']
     Each layer takes the previous layer's output unless it says otherwise ({ type, from:[...] } objects are also accepted). */
  function create(spec, inShape, rng) {
    const L = [], shapes = [inShape];
    spec.forEach((s, i) => {
      const o = Array.isArray(s) ? { type: s[0], a: s[1], b: s[2], c: s[3], scale: s[4] } : Object.assign({}, s);
      const idx = i + 1, from = o.from || [idx - 1];
      if (o.type === 'add' || o.type === 'concat') { from.length = 0; from.push(idx - 1, o.a); }
      const sh = shapes[from[0]];
      const layer = { type: o.type, from, name: o.name || o.type };
      let out;
      if (o.type === 'conv') {
        const outC = o.a, k = o.b || 3, st = o.c || 1, pad = (k - 1) >> 1;
        const n = outC * sh.c * k * k, sd = Math.sqrt(2 / (sh.c * k * k)) * (o.scale || 1);
        layer.k = k; layer.st = st; layer.pad = pad; layer.inC = sh.c; layer.outC = outC;
        layer.W = new Float32Array(n).map(() => gauss(rng) * sd); layer.b = new Float32Array(outC);
        layer.gW = new Float32Array(n); layer.gb = new Float32Array(outC);
        out = { c: outC, h: Math.floor((sh.h + 2 * pad - k) / st) + 1, w: Math.floor((sh.w + 2 * pad - k) / st) + 1 };
      } else if (o.type === 'dense') {
        const nin = sh.c * sh.h * sh.w, nout = o.a, sd = Math.sqrt(2 / nin) * (o.scale || 1);
        layer.nin = nin; layer.nout = nout;
        layer.W = new Float32Array(nin * nout).map(() => gauss(rng) * sd); layer.b = new Float32Array(nout);
        layer.gW = new Float32Array(nin * nout); layer.gb = new Float32Array(nout);
        out = { c: nout, h: 1, w: 1 };
      } else if (o.type === 'pool' || o.type === 'avgpool') out = { c: sh.c, h: sh.h >> 1, w: sh.w >> 1 };
      else if (o.type === 'up') out = { c: sh.c, h: sh.h * 2, w: sh.w * 2 };
      else if (o.type === 'concat') { const s2 = shapes[o.a]; out = { c: sh.c + s2.c, h: sh.h, w: sh.w }; }
      else if (o.type === 'gap') out = { c: sh.c, h: 1, w: 1 };
      else out = { c: sh.c, h: sh.h, w: sh.w };
      if (o.frozen) layer.frozen = true;
      layer.out = out; L.push(layer); shapes.push(out);
    });
    return { layers: L, shapes, inShape };
  }

  function forward(net, x) {
    const outs = [x];
    net.layers.forEach((l) => {
      const a = outs[l.from[0]], o = T(l.out.c, l.out.h, l.out.w), d = o.d;
      if (l.type === 'conv') {
        const { k, st, pad, inC, outC, W, b } = l, H = a.h, Wd = a.w, oh = o.h, ow = o.w, ad = a.d;
        for (let oc = 0; oc < outC; oc++) {
          const ob = oc * oh * ow;
          for (let i = 0; i < oh * ow; i++) d[ob + i] = b[oc];
          for (let ic = 0; ic < inC; ic++) {
            const ib = ic * H * Wd;
            for (let ky = 0; ky < k; ky++) for (let kx = 0; kx < k; kx++) {
              const w = W[((oc * inC + ic) * k + ky) * k + kx];
              if (w === 0) continue;
              for (let oy = 0; oy < oh; oy++) {
                const iy = oy * st + ky - pad; if (iy < 0 || iy >= H) continue;
                const row = ib + iy * Wd, orow = ob + oy * ow;
                for (let ox = 0; ox < ow; ox++) { const ix = ox * st + kx - pad; if (ix >= 0 && ix < Wd) d[orow + ox] += w * ad[row + ix]; }
              }
            }
          }
        }
      } else if (l.type === 'relu') { for (let i = 0; i < d.length; i++) d[i] = a.d[i] > 0 ? a.d[i] : 0; }
      else if (l.type === 'pool' || l.type === 'avgpool') {
        const arg = l.type === 'pool' ? new Int32Array(d.length) : null;
        for (let c = 0; c < o.c; c++) for (let y = 0; y < o.h; y++) for (let x = 0; x < o.w; x++) {
          let best = -Infinity, bi = 0, sum = 0;
          for (let dy = 0; dy < 2; dy++) for (let dx = 0; dx < 2; dx++) { const j = (c * a.h + 2 * y + dy) * a.w + 2 * x + dx, v = a.d[j]; sum += v; if (v > best) { best = v; bi = j; } }
          const oi = (c * o.h + y) * o.w + x;
          if (arg) { d[oi] = best; arg[oi] = bi; } else d[oi] = sum / 4;
        }
        o.arg = arg;
      } else if (l.type === 'up') {
        for (let c = 0; c < o.c; c++) for (let y = 0; y < o.h; y++) for (let x = 0; x < o.w; x++) d[(c * o.h + y) * o.w + x] = a.d[(c * a.h + (y >> 1)) * a.w + (x >> 1)];
      } else if (l.type === 'add') { const bb = outs[l.from[1]].d; for (let i = 0; i < d.length; i++) d[i] = a.d[i] + bb[i]; }
      else if (l.type === 'concat') { d.set(a.d, 0); d.set(outs[l.from[1]].d, a.d.length); }
      else if (l.type === 'gap') { const n = a.h * a.w; for (let c = 0; c < a.c; c++) { let s = 0; for (let i = 0; i < n; i++) s += a.d[c * n + i]; d[c] = s / n; } }
      else if (l.type === 'dense') {
        const { nin, nout, W, b } = l, ad = a.d;
        for (let j = 0; j < nout; j++) { let s = b[j]; const r = j * nin; for (let i = 0; i < nin; i++) s += W[r + i] * ad[i]; d[j] = s; }
      }
      outs.push(o);
    });
    return outs;
  }

  /* gOut: gradient of the loss w.r.t. the last output. Adds into each layer's gW/gb; returns the gradient w.r.t. the input. */
  function backward(net, outs, gOut, opts) {
    const G = outs.map((o) => null), n = net.layers.length;
    G[n] = gOut;
    const acc = (i, g) => { if (!G[i]) G[i] = g; else { const t = G[i]; for (let j = 0; j < t.length; j++) t[j] += g[j]; } };
    const stats = opts && opts.stats;
    for (let li = n - 1; li >= 0; li--) {
      const l = net.layers[li], g = G[li + 1]; if (!g) continue;
      const a = outs[l.from[0]], o = outs[li + 1];
      if (l.type === 'conv') {
        const { k, st, pad, inC, outC, W, gW, gb } = l, H = a.h, Wd = a.w, oh = o.h, ow = o.w, ad = a.d;
        const gi = new Float32Array(ad.length), upd = !l.frozen;
        for (let oc = 0; oc < outC; oc++) {
          const ob = oc * oh * ow;
          if (upd) { let s = 0; for (let i = 0; i < oh * ow; i++) s += g[ob + i]; gb[oc] += s; }
          for (let ic = 0; ic < inC; ic++) {
            const ib = ic * H * Wd;
            for (let ky = 0; ky < k; ky++) for (let kx = 0; kx < k; kx++) {
              const wi = ((oc * inC + ic) * k + ky) * k + kx, w = W[wi]; let sw = 0;
              for (let oy = 0; oy < oh; oy++) {
                const iy = oy * st + ky - pad; if (iy < 0 || iy >= H) continue;
                const row = ib + iy * Wd, orow = ob + oy * ow;
                for (let ox = 0; ox < ow; ox++) { const ix = ox * st + kx - pad; if (ix < 0 || ix >= Wd) continue; const go = g[orow + ox]; sw += go * ad[row + ix]; gi[row + ix] += go * w; }
              }
              if (upd) gW[wi] += sw;
            }
          }
        }
        if (stats) { let s = 0; for (let i = 0; i < g.length; i++) s += g[i] * g[i]; stats.push([li, Math.sqrt(s / g.length)]); }
        acc(l.from[0], gi);
      } else if (l.type === 'relu') { const gi = new Float32Array(g.length); for (let i = 0; i < g.length; i++) gi[i] = a.d[i] > 0 ? g[i] : 0; acc(l.from[0], gi); }
      else if (l.type === 'pool') { const gi = new Float32Array(a.d.length); for (let i = 0; i < g.length; i++) gi[o.arg[i]] += g[i]; acc(l.from[0], gi); }
      else if (l.type === 'avgpool') {
        const gi = new Float32Array(a.d.length);
        for (let c = 0; c < o.c; c++) for (let y = 0; y < o.h; y++) for (let x = 0; x < o.w; x++) { const v = g[(c * o.h + y) * o.w + x] / 4; for (let dy = 0; dy < 2; dy++) for (let dx = 0; dx < 2; dx++) gi[(c * a.h + 2 * y + dy) * a.w + 2 * x + dx] += v; }
        acc(l.from[0], gi);
      } else if (l.type === 'up') {
        const gi = new Float32Array(a.d.length);
        for (let c = 0; c < o.c; c++) for (let y = 0; y < o.h; y++) for (let x = 0; x < o.w; x++) gi[(c * a.h + (y >> 1)) * a.w + (x >> 1)] += g[(c * o.h + y) * o.w + x];
        acc(l.from[0], gi);
      } else if (l.type === 'add') { acc(l.from[0], Float32Array.from(g)); acc(l.from[1], Float32Array.from(g)); }
      else if (l.type === 'concat') { const na = a.d.length; acc(l.from[0], g.slice(0, na)); acc(l.from[1], g.slice(na)); }
      else if (l.type === 'gap') { const nn = a.h * a.w, gi = new Float32Array(a.d.length); for (let c = 0; c < a.c; c++) for (let i = 0; i < nn; i++) gi[c * nn + i] = g[c] / nn; acc(l.from[0], gi); }
      else if (l.type === 'dense') {
        const { nin, nout, W, gW, gb } = l, ad = a.d, gi = new Float32Array(nin), upd = !l.frozen;
        for (let j = 0; j < nout; j++) { const gj = g[j]; if (gj === 0) continue; const r = j * nin; if (upd) gb[j] += gj; for (let i = 0; i < nin; i++) { if (upd) gW[r + i] += gj * ad[i]; gi[i] += gj * W[r + i]; } }
        acc(l.from[0], gi);
      }
    }
    return opts && opts.keepAll ? G : G[0];
  }

  const softmax = (z) => { let m = -Infinity; for (const v of z) if (v > m) m = v; const e = Array.from(z, (v) => Math.exp(v - m)); const s = e.reduce((a, b) => a + b, 0); return e.map((v) => v / s); };
  /* classification loss on the final vector, or per-pixel loss when the output is a map (segmentation) */
  function lossGrad(out, y) {
    if (out.h === 1 && out.w === 1) {
      const p = softmax(out.d), g = new Float32Array(p.length); p.forEach((v, i) => { g[i] = v - (i === y ? 1 : 0); });
      return { loss: -Math.log(p[y] + 1e-9), g, p };
    }
    const K = out.c, n = out.h * out.w, g = new Float32Array(out.d.length); let loss = 0;
    for (let i = 0; i < n; i++) {
      let m = -Infinity; for (let c = 0; c < K; c++) m = Math.max(m, out.d[c * n + i]);
      let s = 0; const e = []; for (let c = 0; c < K; c++) { e.push(Math.exp(out.d[c * n + i] - m)); s += e[c]; }
      for (let c = 0; c < K; c++) { const pc = e[c] / s; g[c * n + i] = (pc - (c === y[i] ? 1 : 0)) / n; if (c === y[i]) loss -= Math.log(pc + 1e-9) / n; }
    }
    return { loss, g };
  }

  function adamStep(net, lr, bsz, state) {
    state.t = (state.t || 0) + 1;
    const b1 = 0.9, b2 = 0.999, t = state.t;
    net.layers.forEach((l, i) => {
      if (!l.W || l.frozen) { if (l.gW) { l.gW.fill(0); l.gb.fill(0); } return; }
      if (!state[i]) state[i] = { mW: new Float32Array(l.W.length), vW: new Float32Array(l.W.length), mb: new Float32Array(l.b.length), vb: new Float32Array(l.b.length) };
      const s = state[i];
      [[l.W, l.gW, s.mW, s.vW], [l.b, l.gb, s.mb, s.vb]].forEach(([P, Gr, M, V]) => {
        for (let j = 0; j < P.length; j++) {
          const gr = Gr[j] / bsz; M[j] = b1 * M[j] + (1 - b1) * gr; V[j] = b2 * V[j] + (1 - b2) * gr * gr;
          P[j] -= lr * (M[j] / (1 - Math.pow(b1, t))) / (Math.sqrt(V[j] / (1 - Math.pow(b2, t))) + 1e-8);
          Gr[j] = 0;
        }
      });
    });
  }

  function sgdStep(net, lr, bsz, state) {
    net.layers.forEach((l, i) => {
      if (!l.W || l.frozen) { if (l.gW) { l.gW.fill(0); l.gb.fill(0); } return; }
      if (!state[i]) state[i] = { vW: new Float32Array(l.W.length), vb: new Float32Array(l.b.length) };
      const s = state[i];
      [[l.W, l.gW, s.vW], [l.b, l.gb, s.vb]].forEach(([P, Gr, V]) => { for (let j = 0; j < P.length; j++) { V[j] = 0.9 * V[j] - lr * Gr[j] / bsz; P[j] += V[j]; Gr[j] = 0; } });
    });
  }

  function predict(net, x) { const outs = forward(net, x); return softmax(outs[outs.length - 1].d); }
  function accuracy(net, X, Y) { if (!X.length) return NaN; let c = 0; X.forEach((x, i) => { if (Lab.argmax(predict(net, x)) === Y[i]) c++; }); return c / X.length; }
  function pixelAcc(net, X, Y) {
    let c = 0, n = 0;
    X.forEach((x, i) => { const o = forward(net, x).pop(), m = o.h * o.w; for (let j = 0; j < m; j++) { let b = 0; for (let k = 1; k < o.c; k++) if (o.d[k * m + j] > o.d[b * m + j]) b = k; if (b === Y[i][j]) c++; n++; } });
    return n ? c / n : NaN;
  }

  /* train with Adam on mini-batches; returns history { tr, te, trAcc, teAcc, grads } */
  function train(net, X, Y, o) {
    const rng = o.rng, hist = { tr: [], te: [], trAcc: [], teAcc: [], grads: [] }, st = {}, bs = o.batch || 16, seg = o.seg;
    const idx = X.map((_, i) => i);
    for (let e = 0; e < o.epochs; e++) {
      Lab.shuffle(idx, rng); let tot = 0;
      for (let s = 0; s < idx.length; s += bs) {
        const end = Math.min(idx.length, s + bs), stats = o.gradStats && s === 0 ? [] : null;
        for (let j = s; j < end; j++) { const i = idx[j], outs = forward(net, X[i]), lg = lossGrad(outs[outs.length - 1], Y[i]); tot += lg.loss; backward(net, outs, lg.g, { stats }); }
        if (stats) hist.grads.push(stats);
        (o.opt === 'sgd' ? sgdStep : adamStep)(net, o.lr, end - s, st);
      }
      hist.tr.push(tot / X.length);
      if (o.Xte) {
        let tl = 0; o.Xte.forEach((x, i) => { tl += lossGrad(forward(net, x).pop(), o.Yte[i]).loss; });
        hist.te.push(tl / Math.max(1, o.Xte.length));
        const evN = Math.min(X.length, 200);
        hist.trAcc.push(seg ? pixelAcc(net, X.slice(0, evN), Y.slice(0, evN)) : accuracy(net, X.slice(0, evN), Y.slice(0, evN)));
        hist.teAcc.push(seg ? pixelAcc(net, o.Xte, o.Yte) : accuracy(net, o.Xte, o.Yte));
      }
      if (o.onEpoch) o.onEpoch(e, hist);
    }
    return hist;
  }

  /* gradient of class k's score w.r.t. the input pixels (saliency, adversarial examples) */
  function inputGrad(net, x, k, useLoss, keepAll) {
    const outs = forward(net, x), out = outs[outs.length - 1];
    let g;
    if (useLoss) g = lossGrad(out, k).g; else { g = new Float32Array(out.d.length); g[k] = 1; }
    const saved = net.layers.map((l) => l.frozen); net.layers.forEach((l) => { l.frozen = true; });
    const gi = backward(net, outs, g, { keepAll });
    net.layers.forEach((l, i) => { l.frozen = saved[i]; });
    return { g: gi, outs };
  }

  function cloneNet(net) {
    return { inShape: net.inShape, shapes: net.shapes, layers: net.layers.map((l) => Object.assign({}, l, l.W ? { W: Float32Array.from(l.W), b: Float32Array.from(l.b), gW: new Float32Array(l.W.length), gb: new Float32Array(l.b.length) } : {})) };
  }

  Lab.CNN = { T, create, forward, backward, lossGrad, softmax, train, predict, accuracy, pixelAcc, inputGrad, cloneNet, adamStep };

  /* ---------- drawing helpers ---------- */
  /* draw one channel of a tensor (or a plain array with w,h) into a box; diverging colours when signed */
  Lab.drawMap = function (ctx, arr, w, h, x0, y0, W, H, opt) {
    opt = opt || {};
    const col = opt.col || Lab.colors(), off = document.createElement('canvas'); off.width = w; off.height = h;
    const oc = off.getContext('2d'), img = oc.createImageData(w, h);
    let lo = opt.lo, hi = opt.hi;
    if (lo === undefined || hi === undefined) { lo = Infinity; hi = -Infinity; for (let i = 0; i < w * h; i++) { const v = arr[(opt.off || 0) + i]; if (v < lo) lo = v; if (v > hi) hi = v; } }
    const signed = opt.signed !== undefined ? opt.signed : lo < 0, pos = Lab.hexRgb(col.accent), neg = Lab.hexRgb(col.c1 || '#d4621a'), bg = Lab.hexRgb(col.plot);
    const ink = opt.gray ? [0, 0, 0] : pos;
    for (let i = 0; i < w * h; i++) {
      const v = arr[(opt.off || 0) + i]; let rgb;
      if (opt.gray) { const t = hi > lo ? (v - lo) / (hi - lo) : 0; const g = opt.invert ? 255 * (1 - t) : 255 * t; rgb = [g, g, g]; }
      else if (signed) { const m = Math.max(Math.abs(lo), Math.abs(hi)) || 1, t = Math.min(1, Math.abs(v) / m); const c = v >= 0 ? pos : neg; rgb = bg.map((b, j) => b + (c[j] - b) * t); }
      else { const t = hi > lo ? (v - lo) / (hi - lo) : 0; rgb = bg.map((b, j) => b + (ink[j] - b) * t); }
      img.data[i * 4] = rgb[0]; img.data[i * 4 + 1] = rgb[1]; img.data[i * 4 + 2] = rgb[2]; img.data[i * 4 + 3] = 255;
    }
    oc.putImageData(img, 0, 0);
    ctx.save(); ctx.imageSmoothingEnabled = !!opt.smooth; ctx.drawImage(off, x0, y0, W, H); ctx.restore();
    if (opt.frame !== false) { ctx.strokeStyle = col.grid; ctx.lineWidth = 1; ctx.strokeRect(x0 + 0.5, y0 + 0.5, W - 1, H - 1); }
  };
  /* draw an RGB image stored as 3 channel planes in [0,1] */
  Lab.drawRGB = function (ctx, t, x0, y0, W, H, smooth) {
    const off = document.createElement('canvas'); off.width = t.w; off.height = t.h;
    const oc = off.getContext('2d'), img = oc.createImageData(t.w, t.h), n = t.w * t.h;
    for (let i = 0; i < n; i++) for (let c = 0; c < 3; c++) img.data[i * 4 + c] = Math.max(0, Math.min(255, 255 * (t.c === 1 ? t.d[i] : t.d[c * n + i])));
    for (let i = 0; i < n; i++) img.data[i * 4 + 3] = 255;
    oc.putImageData(img, 0, 0);
    ctx.save(); ctx.imageSmoothingEnabled = !!smooth; ctx.drawImage(off, x0, y0, W, H); ctx.restore();
  };

  /* ---------- synthetic image data ---------- */
  const scratch = document.createElement('canvas'), sctx = scratch.getContext('2d', { willReadFrequently: true });
  function rasterize(size, draw) {
    const S = 56; scratch.width = S; scratch.height = S;
    sctx.setTransform(1, 0, 0, 1, 0, 0); sctx.fillStyle = '#000'; sctx.fillRect(0, 0, S, S);
    sctx.fillStyle = '#fff'; sctx.strokeStyle = '#fff'; draw(sctx, S);
    const px = sctx.getImageData(0, 0, S, S).data, out = new Float32Array(size * size), f = S / size;
    for (let y = 0; y < size; y++) for (let x = 0; x < size; x++) {
      let s = 0; for (let dy = 0; dy < f; dy++) for (let dx = 0; dx < f; dx++) s += px[((Math.floor(y * f + dy)) * S + Math.floor(x * f + dx)) * 4];
      out[y * size + x] = s / (f * f * 255);
    }
    return out;
  }
  const FONTS = ['bold 40px sans-serif', 'bold 40px serif', 'bold 38px monospace', '40px sans-serif', 'italic bold 40px serif'];
  /* hand-drawn-looking digits: font, size, rotation, shift and stroke all vary; noise adds speckles */
  Lab.makeDigit = function (dgt, size, distort, r) {
    const img = rasterize(size, (c, S) => {
      c.translate(S / 2 + (r() - 0.5) * 10 * distort, S / 2 + (r() - 0.5) * 10 * distort);
      c.rotate((r() - 0.5) * 0.7 * distort); const sc = 1 + (r() - 0.5) * 0.4 * distort; c.scale(sc * (1 + (r() - 0.5) * 0.3 * distort), sc);
      c.font = FONTS[Math.floor(r() * FONTS.length)]; c.textAlign = 'center'; c.textBaseline = 'middle';
      c.lineWidth = 1 + r() * 3 * distort; c.fillText(String(dgt), 0, 2); c.strokeText(String(dgt), 0, 2);
    });
    for (let i = 0; i < img.length; i++) img[i] = Math.min(1, Math.max(0, img[i] + (r() < 0.05 * distort ? r() * 0.8 : 0) + (r() - 0.5) * 0.15 * distort));
    return img;
  };
  Lab.SHAPES = ['circle', 'square', 'triangle', 'cross', 'star', 'heart', 'ring', 'bar'];
  Lab.drawShape = function (c, kind, cx, cy, R, rot) {
    c.save(); c.translate(cx, cy); c.rotate(rot || 0); c.beginPath();
    if (kind === 'circle') c.arc(0, 0, R, 0, 7);
    else if (kind === 'square') c.rect(-R * 0.85, -R * 0.85, R * 1.7, R * 1.7);
    else if (kind === 'triangle') { c.moveTo(0, -R); c.lineTo(R * 0.95, R * 0.75); c.lineTo(-R * 0.95, R * 0.75); c.closePath(); }
    else if (kind === 'cross') { const t = R * 0.35; c.rect(-R, -t, 2 * R, 2 * t); c.rect(-t, -R, 2 * t, 2 * R); }
    else if (kind === 'star') { for (let i = 0; i < 10; i++) { const a = -Math.PI / 2 + i * Math.PI / 5, rr = i % 2 ? R * 0.42 : R; c.lineTo(Math.cos(a) * rr, Math.sin(a) * rr); } c.closePath(); }
    else if (kind === 'heart') { c.moveTo(0, R * 0.8); c.bezierCurveTo(-R * 1.3, -R * 0.1, -R * 0.6, -R * 1.1, 0, -R * 0.4); c.bezierCurveTo(R * 0.6, -R * 1.1, R * 1.3, -R * 0.1, 0, R * 0.8); }
    else if (kind === 'ring') { c.arc(0, 0, R, 0, 7); c.arc(0, 0, R * 0.55, 0, 7, true); }
    else if (kind === 'bar') c.rect(-R, -R * 0.28, 2 * R, R * 0.56);
    c.fill('evenodd'); c.restore();
  };
  Lab.makeShape = function (kind, size, distort, r, opt) {
    opt = opt || {};
    const img = rasterize(size, (c, S) => {
      const R = S * (0.26 + (r() - 0.5) * 0.12 * distort) * (opt.scale || 1);
      const cx = S / 2 + (r() - 0.5) * S * 0.3 * distort * (opt.shift || 1), cy = S / 2 + (r() - 0.5) * S * 0.3 * distort * (opt.shift || 1);
      Lab.drawShape(c, kind, cx, cy, R, (r() - 0.5) * 0.8 * distort);
      if (opt.clutter) for (let i = 0; i < opt.clutter; i++) { c.globalAlpha = 0.5; c.fillRect(r() * S, r() * S, 2 + r() * 4, 2 + r() * 4); c.globalAlpha = 1; }
    });
    for (let i = 0; i < img.length; i++) img[i] = Math.min(1, Math.max(0, img[i] + (r() - 0.5) * 0.25 * distort));
    return img;
  };
  Lab.toT = function (arr, size, c) { return { c: c || 1, h: size, w: size, d: arr }; };
})();
