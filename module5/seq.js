/* Small recurrent-network library for the Module 5 labs: RNN, LSTM and GRU cells with backpropagation
   through time, a sequence classifier, and a GRU encoder-decoder. Plain JS, sized for tiny vocabularies. */
(function () {
  'use strict';
  const Lab = window.Lab;
  const gauss = (r) => Math.sqrt(-2 * Math.log(r() + 1e-12)) * Math.cos(2 * Math.PI * r());
  const sig = (x) => 1 / (1 + Math.exp(-x));
  function param(rows, cols, rng, sd, fill) {
    const w = new Float64Array(rows * cols);
    if (fill !== undefined) w.fill(fill); else for (let i = 0; i < w.length; i++) w[i] = gauss(rng) * sd;
    return { w, g: new Float64Array(rows * cols), rows, cols };
  }
  const GATES = { rnn: ['h'], gru: ['z', 'r', 'n'], lstm: ['i', 'f', 'o', 'g'] };
  function newCell(type, nIn, H, rng) {
    const P = {}, sd = 1 / Math.sqrt(nIn + H);
    GATES[type].forEach((g) => { P['W' + g] = param(H, nIn + H, rng, sd); P['b' + g] = param(H, 1, rng, 0, g === 'f' ? 1 : 0); });
    return { type, nIn, H, P };
  }
  function affine(P, g, v) {
    const W = P['W' + g], b = P['b' + g].w, n = W.cols, z = new Float64Array(W.rows);
    for (let j = 0; j < W.rows; j++) { let s = b[j]; const r = j * n; for (let k = 0; k < n; k++) s += W.w[r + k] * v[k]; z[j] = s; }
    return z;
  }
  function affineBack(P, g, v, dz, dv) {
    const W = P['W' + g], b = P['b' + g], n = W.cols;
    for (let j = 0; j < W.rows; j++) { const d = dz[j]; if (!d) continue; b.g[j] += d; const r = j * n; for (let k = 0; k < n; k++) { W.g[r + k] += d * v[k]; dv[k] += d * W.w[r + k]; } }
  }
  const cat = (a, b) => { const o = new Float64Array(a.length + b.length); o.set(a); o.set(b, a.length); return o; };

  function step(cell, x, h, c) {
    const H = cell.H, xh = cat(x, h), P = cell.P;
    if (cell.type === 'rnn') { const hn = affine(P, 'h', xh).map(Math.tanh); return { xh, h, c, hn, cn: c }; }
    if (cell.type === 'lstm') {
      const i = affine(P, 'i', xh).map(sig), f = affine(P, 'f', xh).map(sig), o = affine(P, 'o', xh).map(sig), g = affine(P, 'g', xh).map(Math.tanh);
      const cn = new Float64Array(H), tc = new Float64Array(H), hn = new Float64Array(H);
      for (let j = 0; j < H; j++) { cn[j] = f[j] * c[j] + i[j] * g[j]; tc[j] = Math.tanh(cn[j]); hn[j] = o[j] * tc[j]; }
      return { xh, h, c, i, f, o, g, cn, tc, hn };
    }
    const z = affine(P, 'z', xh).map(sig), r = affine(P, 'r', xh).map(sig);
    const rh = h.map((v, j) => v * r[j]), xrh = cat(x, rh), n = affine(P, 'n', xrh).map(Math.tanh);
    const hn = new Float64Array(H); for (let j = 0; j < H; j++) hn[j] = (1 - z[j]) * n[j] + z[j] * h[j];
    return { xh, xrh, h, c, z, r, n, hn, cn: c };
  }
  function stepBack(cell, s, dh, dc) {
    const H = cell.H, nIn = cell.nIn, P = cell.P, dxh = new Float64Array(nIn + H);
    let dhp = new Float64Array(H), dcp = new Float64Array(H);
    if (cell.type === 'rnn') {
      const da = dh.map((v, j) => v * (1 - s.hn[j] * s.hn[j])); affineBack(P, 'h', s.xh, da, dxh);
    } else if (cell.type === 'lstm') {
      const di = new Float64Array(H), df = new Float64Array(H), dO = new Float64Array(H), dg = new Float64Array(H);
      for (let j = 0; j < H; j++) {
        const dcn = (dc ? dc[j] : 0) + dh[j] * s.o[j] * (1 - s.tc[j] * s.tc[j]);
        dO[j] = dh[j] * s.tc[j] * s.o[j] * (1 - s.o[j]);
        df[j] = dcn * s.c[j] * s.f[j] * (1 - s.f[j]);
        di[j] = dcn * s.g[j] * s.i[j] * (1 - s.i[j]);
        dg[j] = dcn * s.i[j] * (1 - s.g[j] * s.g[j]);
        dcp[j] = dcn * s.f[j];
      }
      affineBack(P, 'i', s.xh, di, dxh); affineBack(P, 'f', s.xh, df, dxh); affineBack(P, 'o', s.xh, dO, dxh); affineBack(P, 'g', s.xh, dg, dxh);
    } else {
      const dan = new Float64Array(H), dz = new Float64Array(H);
      for (let j = 0; j < H; j++) { dan[j] = dh[j] * (1 - s.z[j]) * (1 - s.n[j] * s.n[j]); dz[j] = dh[j] * (s.h[j] - s.n[j]) * s.z[j] * (1 - s.z[j]); dhp[j] += dh[j] * s.z[j]; }
      const dxrh = new Float64Array(nIn + H); affineBack(P, 'n', s.xrh, dan, dxrh);
      const dr = new Float64Array(H);
      for (let j = 0; j < H; j++) { const drh = dxrh[nIn + j]; dhp[j] += drh * s.r[j]; dr[j] = drh * s.h[j] * s.r[j] * (1 - s.r[j]); }
      for (let k = 0; k < nIn; k++) dxh[k] += dxrh[k];
      affineBack(P, 'z', s.xh, dz, dxh); affineBack(P, 'r', s.xh, dr, dxh);
    }
    for (let j = 0; j < H; j++) dhp[j] += dxh[nIn + j];
    return { dx: dxh.slice(0, nIn), dh: dhp, dc: dcp };
  }
  const softmax = (z) => { let m = -Infinity; for (const v of z) if (v > m) m = v; const e = Array.from(z, (v) => Math.exp(v - m)); const s = e.reduce((a, b) => a + b, 0); return e.map((v) => v / s); };
  function linear(W, b, h) { const o = new Float64Array(W.rows); for (let j = 0; j < W.rows; j++) { let s = b.w[j]; for (let k = 0; k < W.cols; k++) s += W.w[j * W.cols + k] * h[k]; o[j] = s; } return o; }
  function linearBack(W, b, h, d, dh) { for (let j = 0; j < W.rows; j++) { b.g[j] += d[j]; for (let k = 0; k < W.cols; k++) { W.g[j * W.cols + k] += d[j] * h[k]; dh[k] += d[j] * W.w[j * W.cols + k]; } } }

  /* ---------- sequence classifier: read the tokens, classify from the last hidden state ---------- */
  function classifier(type, V, E, H, K, rng) {
    return { type, V, E, H, K, emb: param(V, E, rng, 0.5), cell: newCell(type, E, H, rng), Wo: param(K, H, rng, 1 / Math.sqrt(H)), bo: param(K, 1, rng, 0, 0) };
  }
  function runClassifier(m, toks) {
    let h = new Float64Array(m.H), c = new Float64Array(m.H); const steps = [];
    toks.forEach((t) => { const x = m.emb.w.slice(t * m.E, t * m.E + m.E), s = step(m.cell, x, h, c); s.tok = t; steps.push(s); h = s.hn; c = s.cn; });
    const logits = linear(m.Wo, m.bo, h);
    return { steps, h, p: softmax(logits), probsAt: steps.map((s) => softmax(linear(m.Wo, m.bo, s.hn))) };
  }
  function backClassifier(m, run, y) {
    const d = run.p.map((v, i) => v - (i === y ? 1 : 0)); let dh = new Float64Array(m.H), dc = new Float64Array(m.H);
    linearBack(m.Wo, m.bo, run.h, d, dh);
    const norms = [];
    for (let t = run.steps.length - 1; t >= 0; t--) {
      norms[t] = Math.sqrt(dh.reduce((a, v) => a + v * v, 0));
      const s = run.steps[t], b = stepBack(m.cell, s, dh, dc);
      for (let k = 0; k < m.E; k++) m.emb.g[s.tok * m.E + k] += b.dx[k];
      dh = b.dh; dc = b.dc;
    }
    return { loss: -Math.log(run.p[y] + 1e-9), norms };
  }

  /* ---------- GRU/LSTM/RNN encoder-decoder (no attention): the whole input squeezed into one vector ---------- */
  function seq2seq(type, V, E, H, rng) {
    return { type, V, E, H, emb: param(V, E, rng, 0.5), enc: newCell(type, E, H, rng), dec: newCell(type, E, H, rng), Wo: param(V, H, rng, 1 / Math.sqrt(H)), bo: param(V, 1, rng, 0, 0) };
  }
  const BOS = 0, EOS = 1;
  function encode(m, src) {
    let h = new Float64Array(m.H), c = new Float64Array(m.H); const steps = [];
    src.forEach((t) => { const x = m.emb.w.slice(t * m.E, (t + 1) * m.E), s = step(m.enc, x, h, c); s.tok = t; steps.push(s); h = s.hn; c = s.cn; });
    return { steps, h, c };
  }
  function lossS2S(m, src, tgt, train) {
    const en = encode(m, src); let h = en.h, c = en.c; const steps = [], ps = [], ins = [BOS].concat(tgt), outs = tgt.concat([EOS]);
    ins.forEach((t) => { const x = m.emb.w.slice(t * m.E, (t + 1) * m.E), s = step(m.dec, x, h, c); s.tok = t; steps.push(s); ps.push(softmax(linear(m.Wo, m.bo, s.hn))); h = s.hn; c = s.cn; });
    let loss = 0; outs.forEach((y, t) => { loss -= Math.log(ps[t][y] + 1e-9); });
    if (!train) return loss / outs.length;
    let dh = new Float64Array(m.H), dc = new Float64Array(m.H);
    for (let t = steps.length - 1; t >= 0; t--) {
      const d = ps[t].map((v, i) => v - (i === outs[t] ? 1 : 0)), dh2 = Float64Array.from(dh);
      linearBack(m.Wo, m.bo, steps[t].hn, d, dh2);
      const b = stepBack(m.dec, steps[t], dh2, dc);
      for (let k = 0; k < m.E; k++) m.emb.g[steps[t].tok * m.E + k] += b.dx[k];
      dh = b.dh; dc = b.dc;
    }
    for (let t = en.steps.length - 1; t >= 0; t--) {
      const b = stepBack(m.enc, en.steps[t], dh, dc);
      for (let k = 0; k < m.E; k++) m.emb.g[en.steps[t].tok * m.E + k] += b.dx[k];
      dh = b.dh; dc = b.dc;
    }
    return loss / outs.length;
  }
  function decode(m, src, maxLen) {
    const en = encode(m, src); let h = en.h, c = en.c, t = BOS; const out = [];
    for (let i = 0; i < maxLen; i++) { const x = m.emb.w.slice(t * m.E, (t + 1) * m.E), s = step(m.dec, x, h, c); h = s.hn; c = s.cn; t = Lab.argmax(softmax(linear(m.Wo, m.bo, h))); if (t === EOS) break; out.push(t); }
    return { out, context: en.h, encSteps: en.steps };
  }

  /* ---------- Adam over every parameter in a model, with gradient clipping ---------- */
  function params(m) { const L = []; (function walk(o) { for (const k in o) { const v = o[k]; if (v && v.w && v.g) L.push(v); else if (v && typeof v === 'object' && !ArrayBuffer.isView(v) && k !== 'type') walk(v); } })(m); return L; }
  function adam(m, lr, bsz, state, clip) {
    const P = params(m); state.t = (state.t || 0) + 1; const t = state.t;
    let n2 = 0; P.forEach((p) => { for (let i = 0; i < p.g.length; i++) n2 += (p.g[i] / bsz) ** 2; });
    const sc = clip && Math.sqrt(n2) > clip ? clip / Math.sqrt(n2) : 1;
    P.forEach((p, k) => {
      if (!state[k]) state[k] = { m: new Float64Array(p.w.length), v: new Float64Array(p.w.length) };
      const S = state[k];
      for (let i = 0; i < p.w.length; i++) {
        const g = (p.g[i] / bsz) * sc; S.m[i] = 0.9 * S.m[i] + 0.1 * g; S.v[i] = 0.999 * S.v[i] + 0.001 * g * g;
        p.w[i] -= lr * (S.m[i] / (1 - 0.9 ** t)) / (Math.sqrt(S.v[i] / (1 - 0.999 ** t)) + 1e-8); p.g[i] = 0;
      }
    });
    return Math.sqrt(n2);
  }

  /* ---------- toy sentiment task with negation and a gap of filler words (Module 5 labs 5.5, 5.6) ---------- */
  const POS = ['good', 'great', 'fun', 'lovely'], NEG = ['bad', 'awful', 'dull', 'boring'], FILL = ['really', 'very', 'quite', 'truly', 'so', 'rather'];
  const WORDS = ['<pad>', 'the', 'film', 'plot', 'show', 'was', 'is', 'not', 'never', 'overall', 'today'].concat(POS, NEG, FILL);
  const ID = {}; WORDS.forEach((w, i) => { ID[w] = i; });
  Lab.SentTask = {
    words: WORDS, id: ID, pos: POS, neg: NEG, fill: FILL,
    make(r, gap) {
      const pick = (a) => a[Math.floor(r() * a.length)], w = ['the', pick(['film', 'plot', 'show']), pick(['was', 'is'])];
      const negd = r() < 0.5, good = r() < 0.5;
      if (negd) w.push(pick(['not', 'never']));
      for (let i = 0; i < gap; i++) w.push(pick(FILL));
      w.push(good ? pick(POS) : pick(NEG));
      if (r() < 0.4) w.push(pick(['overall', 'today']));
      return { words: w, toks: w.map((x) => ID[x]), y: good !== negd ? 1 : 0, gap, negd };
    },
    set(r, n, maxGap, minGap) { const lo = minGap || 0, out = []; for (let i = 0; i < n; i++) out.push(this.make(r, lo + Math.floor(r() * (maxGap - lo + 1)))); return out; },
    parse(text) { const w = String(text).toLowerCase().split(/[^a-z]+/).filter((x) => x && ID[x] !== undefined); return { words: w, toks: w.map((x) => ID[x]) }; },
    train(m, data, o) {
      const st = {}, idx = data.map((_, i) => i), hist = { loss: [], acc: [] }, bs = o.batch || 8;
      for (let e = 0; e < o.epochs; e++) {
        Lab.shuffle(idx, o.rng); let L = 0, c = 0;
        for (let s = 0; s < idx.length; s += bs) {
          const end = Math.min(idx.length, s + bs);
          for (let j = s; j < end; j++) { const d = data[idx[j]], run = runClassifier(m, d.toks); L += backClassifier(m, run, d.y).loss; if (Lab.argmax(run.p) === d.y) c++; }
          adam(m, o.lr, end - s, st, 5);
        }
        hist.loss.push(L / data.length); hist.acc.push(c / data.length);
        if (o.Xte) hist.te = (hist.te || []).concat([this.acc(m, o.Xte)]);
      }
      return hist;
    },
    acc(m, data) { let c = 0; data.forEach((d) => { if (Lab.argmax(runClassifier(m, d.toks).p) === d.y) c++; }); return c / Math.max(1, data.length); },
    byGap(m, data, G) { const ok = new Array(G + 1).fill(0), n = new Array(G + 1).fill(0); data.forEach((d) => { if (d.gap > G) return; n[d.gap]++; if (Lab.argmax(runClassifier(m, d.toks).p) === d.y) ok[d.gap]++; }); return ok.map((v, i) => n[i] ? v / n[i] : NaN); }
  };

  Lab.Seq = { classifier, runClassifier, backClassifier, seq2seq, lossS2S, decode, encode, adam, softmax, BOS, EOS, step, newCell };
})();
