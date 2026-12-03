/* Small neural-network library for the Module 3 labs: dense layers, activations, initialisation,
   optimisers, L2, dropout, layer norm, snapshots for replay, and a network diagram. */
(function () {
  'use strict';
  const Lab = window.Lab;

  Lab.ACTS = {
    sigmoid: { f: (z) => 1 / (1 + Math.exp(-z)), d: (z) => { const s = 1 / (1 + Math.exp(-z)); return s * (1 - s); } },
    tanh: { f: (z) => Math.tanh(z), d: (z) => { const t = Math.tanh(z); return 1 - t * t; } },
    relu: { f: (z) => (z > 0 ? z : 0), d: (z) => (z > 0 ? 1 : 0) },
    leaky: { f: (z) => (z > 0 ? z : 0.1 * z), d: (z) => (z > 0 ? 1 : 0.1) },
    linear: { f: (z) => z, d: () => 1 },
    step: { f: (z) => (z > 0 ? 1 : 0), d: () => 0 }
  };
  Lab.FEATURES = {
    xy: { label: 'x₁, x₂', names: ['x₁', 'x₂'], f: (p) => [p[0], p[1]] },
    sq: { label: 'x₁, x₂, x₁², x₂², x₁x₂', names: ['x₁', 'x₂', 'x₁²', 'x₂²', 'x₁x₂'], f: (p) => [p[0], p[1], p[0] * p[0], p[1] * p[1], p[0] * p[1]] },
    sin: { label: 'x₁, x₂, sin x₁, sin x₂', names: ['x₁', 'x₂', 'sin x₁', 'sin x₂'], f: (p) => [p[0], p[1], Math.sin(3 * p[0]), Math.sin(3 * p[1])] }
  };

  function initW(nOut, nIn, scheme, rng) {
    const sd = scheme === 'zeros' ? 0 : scheme === 'small' ? 0.01 : scheme === 'large' ? 2 : scheme === 'he' ? Math.sqrt(2 / nIn) : Math.sqrt(1 / nIn);
    return [...Array(nOut)].map(() => [...Array(nIn)].map(() => Lab.gauss(rng) * sd));
  }

  /* net = { sizes, W[l][out][in], b[l][out], act, ln } */
  Lab.makeNet = function (sizes, o, rng) {
    const W = [], b = [];
    for (let l = 0; l < sizes.length - 1; l++) { W.push(initW(sizes[l + 1], sizes[l], o.init || 'xavier', rng)); b.push(new Array(sizes[l + 1]).fill(0)); }
    return { sizes, W, b, act: o.act || 'tanh', ln: !!o.ln };
  };
  Lab.cloneNet = (n) => ({ sizes: n.sizes, act: n.act, ln: n.ln, W: n.W.map((m) => m.map((r) => r.slice())), b: n.b.map((r) => r.slice()) });

  /* forward pass; keeps everything needed for backprop. drop = keep-probability masks (training only) */
  Lab.forward = function (net, x, drop, rng) {
    const A = Lab.ACTS[net.act], L = net.W.length, cache = { a: [x], z: [], zn: [], sig: [], mask: [] };
    let a = x;
    for (let l = 0; l < L; l++) {
      const z = net.W[l].map((row, i) => { let s = net.b[l][i]; for (let j = 0; j < row.length; j++) s += row[j] * a[j]; return s; });
      cache.z.push(z);
      if (l === L - 1) { cache.out = z; cache.p = Lab.softmax(z); break; }
      let pre = z;
      if (net.ln && z.length > 1) {
        const mu = z.reduce((s, v) => s + v, 0) / z.length, va = z.reduce((s, v) => s + (v - mu) ** 2, 0) / z.length, sg = Math.sqrt(va + 1e-5);
        pre = z.map((v) => (v - mu) / sg); cache.sig.push(sg);
      } else cache.sig.push(null);
      cache.zn.push(pre);
      let h = pre.map(A.f);
      if (drop && drop < 1) { const m = h.map(() => (rng() < drop ? 1 / drop : 0)); h = h.map((v, i) => v * m[i]); cache.mask.push(m); } else cache.mask.push(null);
      cache.a.push(h); a = h;
    }
    return cache;
  };
  Lab.predictNet = (net, x) => Lab.forward(net, x).p;

  /* backward for one example: returns grads {W, b} and per-layer deltas */
  Lab.backward = function (net, c, yi) {
    const A = Lab.ACTS[net.act], L = net.W.length, gW = [], gb = [], deltas = [];
    let d = c.p.map((v, k) => v - (k === yi ? 1 : 0));
    for (let l = L - 1; l >= 0; l--) {
      const ap = c.a[l];
      gW[l] = d.map((di) => ap.map((aj) => di * aj)); gb[l] = d.slice(); deltas[l] = d.slice();
      if (l === 0) break;
      let da = ap.map((_, j) => { let s = 0; for (let i = 0; i < d.length; i++) s += net.W[l][i][j] * d[i]; return s; });
      const m = c.mask[l - 1]; if (m) da = da.map((v, j) => v * m[j]);
      const pre = c.zn[l - 1];
      let dz = da.map((v, j) => v * A.d(pre[j]));
      const sg = c.sig[l - 1];
      if (sg) { const n = dz.length, m1 = dz.reduce((s, v) => s + v, 0) / n, m2 = dz.reduce((s, v, j) => s + v * pre[j], 0) / n; dz = dz.map((v, j) => (v - m1 - pre[j] * m2) / sg); }
      d = dz;
    }
    return { gW, gb, deltas };
  };

  function lossAcc(net, X, y) {
    if (!X.length) return [NaN, NaN];
    let l = 0, ok = 0;
    X.forEach((x, i) => { const p = Lab.predictNet(net, x); l -= Math.log(p[y[i]] + 1e-12); if (Lab.argmax(p) === y[i]) ok++; });
    return [l / X.length, ok / X.length];
  }
  Lab.lossAcc = lossAcc;

  /* full training loop */
  Lab.trainNet = function (X, y, K, o) {
    const rng = o.rng, feat = o.features ? Lab.FEATURES[o.features].f : (p) => p;
    const F = X.map(feat), Fte = (o.Xte || []).map(feat), Fva = (o.Xva || []).map(feat);
    const sizes = [F[0].length].concat(o.hidden || [], [K]);
    const net = Lab.makeNet(sizes, o, rng);
    const st = net.W.map((m) => ({ mW: m.map((r) => r.map(() => 0)), vW: m.map((r) => r.map(() => 0)) })).map((s, l) => Object.assign(s, { mb: net.b[l].map(() => 0), vb: net.b[l].map(() => 0) }));
    const hist = { tr: [], te: [], va: [], trAcc: [], teAcc: [], grad: [] }, snaps = [];
    const every = Math.max(1, Math.floor(o.epochs / 40));
    const snap = (e) => snaps.push({ epoch: e, net: Lab.cloneNet(net) });
    snap(0);
    let t = 0, best = { loss: Infinity, net: null, epoch: 0 }, stoppedAt = null;
    const bs = Math.max(1, Math.min(o.batch || 16, F.length));
    for (let e = 1; e <= o.epochs; e++) {
      const idx = Lab.shuffle([...Array(F.length).keys()], rng), gsum = net.W.map(() => 0); let nb = 0;
      for (let s = 0; s < idx.length; s += bs) {
        const B = idx.slice(s, s + bs), GW = net.W.map((m) => m.map((r) => r.map(() => 0))), Gb = net.b.map((r) => r.map(() => 0));
        B.forEach((i) => {
          const c = Lab.forward(net, F[i], o.dropout ? 1 - o.dropout : 0, rng), g = Lab.backward(net, c, y[i]);
          for (let l = 0; l < GW.length; l++) { for (let a = 0; a < GW[l].length; a++) { Gb[l][a] += g.gb[l][a] / B.length; for (let b2 = 0; b2 < GW[l][a].length; b2++) GW[l][a][b2] += g.gW[l][a][b2] / B.length; } }
        });
        t++; nb++;
        for (let l = 0; l < GW.length; l++) {
          let ss = 0;
          for (let a = 0; a < GW[l].length; a++) for (let b2 = 0; b2 < GW[l][a].length; b2++) { GW[l][a][b2] += (o.l2 || 0) * net.W[l][a][b2]; ss += GW[l][a][b2] ** 2; }
          gsum[l] += Math.sqrt(ss);
          const upd = (P, G, M, V) => {
            for (let a = 0; a < G.length; a++) {
              const rowP = Array.isArray(P[a]) ? P[a] : null;
              const len = rowP ? G[a].length : 1;
              for (let b2 = 0; b2 < len; b2++) {
                const g = rowP ? G[a][b2] : G[a];
                let m = rowP ? M[a][b2] : M[a], v = rowP ? V[a][b2] : V[a], step;
                if (o.opt === 'momentum') { m = 0.9 * m + g; step = o.lr * m; }
                else if (o.opt === 'rmsprop') { v = 0.9 * v + 0.1 * g * g; step = (o.lr * g) / (Math.sqrt(v) + 1e-8); }
                else if (o.opt === 'adam') { m = 0.9 * m + 0.1 * g; v = 0.999 * v + 0.001 * g * g; step = (o.lr * (m / (1 - Math.pow(0.9, t)))) / (Math.sqrt(v / (1 - Math.pow(0.999, t))) + 1e-8); }
                else step = o.lr * g;
                if (rowP) { rowP[b2] -= step; M[a][b2] = m; V[a][b2] = v; } else { P[a] -= step; M[a] = m; V[a] = v; }
              }
            }
          };
          upd(net.W[l], GW[l], st[l].mW, st[l].vW);
          upd(net.b[l], Gb[l], st[l].mb, st[l].vb);
        }
      }
      hist.grad.push(gsum.map((v) => v / nb));
      const [lt, at] = lossAcc(net, F, y), [le, ae] = lossAcc(net, Fte, o.yte || []);
      hist.tr.push(lt); hist.trAcc.push(at); hist.te.push(le); hist.teAcc.push(ae);
      if (Fva.length) {
        const [lv] = lossAcc(net, Fva, o.yva); hist.va.push(lv);
        if (lv < best.loss - 1e-4) best = { loss: lv, net: Lab.cloneNet(net), epoch: e };
        else if (o.patience && e - best.epoch >= o.patience) { stoppedAt = e; snap(e); break; }
      }
      if (!isFinite(lt)) { snap(e); break; }
      if (e % every === 0 || e === o.epochs) snap(e);
    }
    let finalNet = net;
    if (o.patience && best.net) finalNet = best.net;
    return { net: finalNet, last: net, hist, snaps, feat, sizes, stoppedAt, bestEpoch: best.epoch };
  };

  /* draw a network: neurons as circles, weights as lines (blue = positive, orange = negative) */
  Lab.drawNet = function (canvas, net, opt) {
    opt = opt || {};
    const col = Lab.colors(), dpr = window.devicePixelRatio || 1, w = canvas.clientWidth || 400, h = canvas.clientHeight || 260;
    canvas.width = w * dpr; canvas.height = h * dpr;
    const ctx = canvas.getContext('2d'); ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    const S = net.sizes, cols = S.length, padX = opt.padX || 46, padY = 22;
    const pos = S.map((n, l) => [...Array(n)].map((_, i) => [padX + (l / (cols - 1)) * (w - 2 * padX), n === 1 ? h / 2 : padY + (i / (n - 1)) * (h - 2 * padY)]));
    let maxW = 1e-9; net.W.forEach((m) => m.forEach((r) => r.forEach((v) => { maxW = Math.max(maxW, Math.abs(v)); })));
    for (let l = 0; l < net.W.length; l++) for (let i = 0; i < S[l + 1]; i++) for (let j = 0; j < S[l]; j++) {
      const v = net.W[l][i][j], a = pos[l][j], b = pos[l + 1][i];
      ctx.strokeStyle = v >= 0 ? col.accent : col.c1; ctx.globalAlpha = 0.2 + 0.8 * Math.min(1, Math.abs(v) / maxW);
      ctx.lineWidth = 0.6 + 3.4 * Math.min(1, Math.abs(v) / maxW);
      ctx.beginPath(); ctx.moveTo(a[0], a[1]); ctx.lineTo(b[0], b[1]); ctx.stroke();
      if (opt.edgeText) { const t = opt.edgeText(l, i, j); if (t) { ctx.globalAlpha = 1; ctx.fillStyle = col.ink; ctx.font = '10px "IBM Plex Mono", monospace'; const fx = 0.3 + 0.12 * (j % 3); ctx.fillText(t, a[0] + (b[0] - a[0]) * fx - 12, a[1] + (b[1] - a[1]) * fx - 3); } }
    }
    ctx.globalAlpha = 1;
    pos.forEach((layer, l) => layer.forEach(([x, y], i) => {
      const r = opt.radius || (S.length > 6 ? 7 : 11);
      ctx.beginPath(); ctx.arc(x, y, r, 0, 7); ctx.fillStyle = col.surface; ctx.fill(); ctx.lineWidth = 1.6; ctx.strokeStyle = col.ink; ctx.stroke();
      if (opt.nodeText) { const t = opt.nodeText(l, i); if (t) { ctx.fillStyle = col.ink; ctx.font = '600 10.5px "IBM Plex Mono", monospace'; ctx.fillText(t, x + r + 3, y - r + 2); } }
    }));
    ctx.fillStyle = col.muted; ctx.font = '11px "IBM Plex Sans", sans-serif'; ctx.textAlign = 'center';
    S.forEach((n, l) => ctx.fillText(l === 0 ? 'inputs' : l === S.length - 1 ? 'outputs' : 'hidden ' + l, pos[l][0][0], h - 4));
    ctx.textAlign = 'left';
    if (opt.inNames) { ctx.textAlign = 'right'; ctx.fillStyle = col.ink; ctx.font = '11px "IBM Plex Mono", monospace'; opt.inNames.forEach((t, i) => ctx.fillText(t, pos[0][i][0] - 14, pos[0][i][1] + 4)); ctx.textAlign = 'left'; }
  };
})();
