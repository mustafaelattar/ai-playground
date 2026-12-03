PAGES = []

# ---------------------------------------------------------------- 4.4
PAGES.append(dict(
id='cnn', num='4.4', level='Core', task='A whole network', name='Convolutional network (LeNet-style)', short='CNN (LeNet-style)',
lead='Stack the pieces: convolution finds simple patterns, ReLU keeps the useful ones, pooling shrinks the map, and a second round finds patterns of patterns. A final layer turns them into a score for each class. Train one in your browser, then draw for it.',
how=[
 'Layer 1: a few 3 × 3 filters scan the 16 × 16 picture and make one feature map each (edges, corners, strokes).',
 'ReLU sets negative values to zero; pooling halves each side (16 → 8).',
 'Layer 2: more filters scan the layer-1 maps and combine them into bigger parts (loops, crossings). Pool again (8 → 4).',
 'The last maps are flattened into one list and a dense layer gives one score per class. Softmax turns scores into probabilities.',
 'Training adjusts every filter weight with gradient descent (Adam) so the right class gets a high probability. Nobody designs the filters.'],
tries=[
 'Draw a digit on the pad. The probabilities update as you draw. Which digits does it confuse?',
 'Look at the feature maps beside the pad: which layer-1 maps light up for vertical strokes?',
 'Train with 2 filters in each layer, then with 8 and 16. How much does test accuracy change, and how much slower is it?',
 'Raise the distortion and the number of images together. More varied training data usually helps your drawings most.'],
script=r'''
const S = 16;
const sets = {
  digits: { label: 'Digits 0–9', dim: 0, gen: (n, s, r) => Lab.makeImages('digits', n, S, 0.3 + s, r), thumb: Lab.imageThumb('digits') },
  shapes: { label: 'Four shapes', dim: 0, gen: (n, s, r) => Lab.makeImages('shapes', n, S, 0.3 + s, r), thumb: Lab.imageThumb('shapes') }
};
let A = null, M = null, pad = new Float32Array(S * S), lay = null, testIdx = 0;
function loadTest(i) { const d = A.data; if (!d || !d.Xte.length) return; testIdx = (i + d.Xte.length) % d.Xte.length; pad = Float32Array.from(d.Xte[testIdx].d); }
document.addEventListener('click', (e) => {
  if (!A) return;
  if (e.target.id === 'pad-clear') { pad = new Float32Array(S * S); A.redraw(); A.results(); }
  if (e.target.id === 'pad-test') { loadTest(testIdx + 1); A.redraw(); A.results(); }
});
Lab.unsup({ id: 'cnn', sets, defaults: { dataset: 'digits', n: 600, noise: 0.3, test: 0.2 }, slow: true, slowText: 'Training the CNN in your browser…',
  dataFields: { n: 'Training images', nMin: 200, nMax: 1200, nStep: 100, noise: 'Distortion', noiseShort: 'Distortion', noiseHint: 'Rotation, size, thickness, position and speckles vary more.', noReseed: false },
  mainKind: 'custom', mainAspect: 1, mainTitle: () => 'Drawing pad: draw with the mouse or a finger',
  legend: () => '<button class="btn" type="button" id="pad-clear">Clear the pad</button><button class="btn" type="button" id="pad-test">Next test image</button>',
  readout: () => 'The network re-reads the pad every time it changes.',
  params: [
    { id: 'c1', label: 'Filters in layer 1', type: 'range', min: 2, max: 8, step: 1, value: 6 },
    { id: 'c2', label: 'Filters in layer 2', type: 'range', min: 2, max: 16, step: 2, value: 12 },
    { id: 'k', label: 'Filter size', type: 'select', value: '3', options: [['3', '3 × 3'], ['5', '5 × 5']] },
    { id: 'epochs', label: 'Epochs', type: 'range', min: 1, max: 15, step: 1, value: 6 },
    { id: 'lr', label: 'Learning rate (Adam)', type: 'range', min: -3.3, max: -1.7, step: 0.1, value: -2.3, log: true }
  ],
  drawMain(g, col) {
    const cell = Math.floor(Math.min(g.w, g.h) / S), x0 = (g.w - cell * S) / 2, y0 = (g.h - cell * S) / 2; lay = { x0, y0, cell };
    Lab.drawMap(g.ctx, pad, S, S, x0, y0, cell * S, cell * S, { gray: true, lo: 0, hi: 1, col });
    g.ctx.strokeStyle = 'rgba(128,128,128,.25)'; g.ctx.beginPath(); for (let i = 1; i < S; i++) { g.ctx.moveTo(x0 + i * cell + 0.5, y0); g.ctx.lineTo(x0 + i * cell + 0.5, y0 + S * cell); g.ctx.moveTo(x0, y0 + i * cell + 0.5); g.ctx.lineTo(x0 + S * cell, y0 + i * cell + 0.5); } g.ctx.stroke();
  },
  pointer(type, e) {
    if (e.view !== 'main' || !lay || !e.down || type === 'pointerup' || type === 'pointerleave') return;
    const x = (e.x - lay.x0) / lay.cell, y = (e.y - lay.y0) / lay.cell; if (x < -1 || y < -1 || x > S + 1 || y > S + 1) return;
    Lab.paint(pad, S, x, y, 0.95, 1); return 'results';
  },
  fit(X, p, ctx) {
    A = ctx.api; const d = A.data, K = Lab.IMAGE_SETS[ctx.key].names.length, k = +p.k;
    const net = Lab.CNN.create([['conv', p.c1, k], ['relu'], ['pool'], ['conv', p.c2, k], ['relu'], ['pool'], ['dense', K]], { c: 1, h: S, w: S }, ctx.rng);
    const hist = Lab.CNN.train(net, d.Xtr, d.ytr, { epochs: p.epochs, lr: p.lr, batch: 16, rng: ctx.rng, Xte: d.Xte, Yte: d.yte });
    const names = Lab.IMAGE_SETS[ctx.key].names; loadTest(0);
    const CM = names.map(() => names.map(() => 0)); d.Xte.forEach((x, i) => { CM[d.yte[i]][Lab.argmax(Lab.CNN.predict(net, x))]++; });
    const nW = net.layers.reduce((a, l) => a + (l.W ? l.W.length + l.b.length : 0), 0);
    return M = {
      results() {
        const pr = Lab.CNN.predict(net, { c: 1, h: S, w: S, d: pad }), top = Lab.argmax(pr), drawn = pad.some((v) => v > 0.1);
        return `<div class="tiles"><div class="tile test"><span class="k">Test accuracy</span><span class="v">${(hist.teAcc.at(-1) * 100).toFixed(1)}%</span><span class="s">on ${d.Xte.length} unseen images</span></div>` +
          `<div class="tile"><span class="k">Training accuracy</span><span class="v">${(hist.trAcc.at(-1) * 100).toFixed(1)}%</span><span class="s">${nW} weights learned</span></div></div>` +
          `<h3>The pad says: ${drawn ? names[top] : '(empty)'}</h3>` + (drawn ? Lab.probBars(pr, names, 5) : '<p class="status">Draw something on the pad.</p>');
      },
      info() { return `<h3>Mistakes on the test set</h3>${Lab.cmTable(CM, names)}<p>Rows are the true class, columns what the network said. Red numbers are mistakes.</p>`; },
      charts: [{ title: 'Accuracy while training', series: [{ label: 'training', values: hist.trAcc, color: 'c0' }, { label: 'test', values: hist.teAcc, color: 'c1' }], xlabel: 'epoch', yMin: 0, yMax: 1, note: '<span class="cls" style="background:var(--c0)"></span>training <span class="cls" style="background:var(--c1)"></span>test' },
               { title: 'Loss while training', series: [{ label: 'training', values: hist.tr, color: 'c0' }, { label: 'test', values: hist.te, color: 'c1' }], xlabel: 'epoch', yMin: 0 }],
      second: { title: 'Inside the network, for the pad', aspect: 1.05, draw(g, col) {
        const outs = Lab.CNN.forward(net, { c: 1, h: S, w: S, d: pad }), ctx = g.ctx, W = g.w;
        const rows = [['layer 1 maps (16 × 16)', outs[2]], ['after pooling (8 × 8)', outs[3]], ['layer 2 maps (8 × 8)', outs[5]]];
        let y = 4; ctx.font = '11.5px "IBM Plex Sans", sans-serif'; ctx.fillStyle = col.muted;
        rows.forEach(([lbl, t]) => {
          const n = t.c, per = Math.min(8, n), sz = Math.min(64, Math.floor((W - 8 - (per - 1) * 4) / per)), lines = Math.ceil(n / per);
          ctx.fillStyle = col.muted; ctx.fillText(lbl, 4, y + 10); y += 16;
          for (let c = 0; c < n; c++) Lab.drawMap(ctx, t.d, t.w, t.h, 4 + (c % per) * (sz + 4), y + Math.floor(c / per) * (sz + 4), sz, sz, { gray: true, lo: 0, off: c * t.w * t.h, col });
          y += lines * (sz + 4) + 6;
        });
        const pr = Lab.CNN.softmax(outs.at(-1).d), bw = (W - 8) / names.length - 3, bh = Math.max(30, g.h - y - 22);
        ctx.fillStyle = col.muted; ctx.fillText('probability of each class', 4, y + 10); y += 14;
        pr.forEach((v, i) => { ctx.fillStyle = i === Lab.argmax(pr) ? col.accent : col.grid; ctx.fillRect(4 + i * (bw + 3), y + bh * (1 - v), bw, bh * v); ctx.fillStyle = col.ink; ctx.textAlign = 'center'; ctx.fillText(names[i].slice(0, 4), 4 + i * (bw + 3) + bw / 2, y + bh + 13); ctx.textAlign = 'left'; });
      } }
    };
  },
  statusText: (d) => `Trained on ${d.Xtr.length} images, tested on ${d.Xte.length} unseen ones`
});
'''))

# ---------------------------------------------------------------- 4.5
PAGES.append(dict(
id='deep-cnn', num='4.5', level='Plus', task='Going deeper', name='Deep CNNs and skip connections (ResNet)', short='Deep CNNs and ResNet',
lead='More layers should mean more power, yet very deep plain networks are often harder to train than shallow ones: every layer scrambles the signal a little, and the error signal has to come back through all of them. ResNet adds skip connections, shortcuts that let each block start out as "do nothing", and depth starts to help again.',
how=[
 'A plain network passes the picture through convolution after convolution: x → layer → layer → …',
 'In training, the error signal (the gradient) travels backwards through every layer and gets multiplied at each one. Through many layers it gets noisy, and it can shrink or blow up, so training stalls or jumps around.',
 'A residual block adds its input back to its output: out = layer(x) + x. The "+ x" is a skip connection.',
 'Each block starts with small weights, so at first it barely changes x: a 12-layer ResNet starts out behaving like a shallow network and adds depth only where it helps.',
 'Both versions here use plain gradient descent with momentum (no Adam), the same pictures, the same depth and the same number of weights.'],
tries=[
 'Start with depth 4: both versions do about as well.',
 'Use depth 12 or 14. Compare the loss curves: which one falls steadily, and which one stalls or jumps around?',
 'Look at the gradient bars: in the plain network, how different are the first and last layers?',
 'Lower the learning rate. Does the plain network catch up, or does it just get slower?'],
script=r'''
const S = 10;
const sets = { bars: { label: 'Bars, crosses, squares, rings', dim: 0, gen: (n, s, r) => Lab.makeImages('bars', n, S, 0.3 + s, r), thumb: Lab.imageThumb('bars') },
  shapes: { label: 'Four shapes', dim: 0, gen: (n, s, r) => Lab.makeImages('shapes', n, S, 0.3 + s, r), thumb: Lab.imageThumb('shapes') } };
function build(depth, w, skip, r) {
  const spec = [['conv', w, 3], ['relu']];
  for (let i = 1; i < depth; i++) {
    const inIdx = spec.length; spec.push(['conv', w, 3, 1]); spec.push(['relu']);
    if (skip) spec.push(['add', inIdx]);
    if (skip) spec[spec.length - 3][4] = 0.1;
  }
  spec.push(['pool'], ['dense', 4]);
  return Lab.CNN.create(spec, { c: 1, h: S, w: S }, r);
}
Lab.unsup({ id: 'deep-cnn', sets, defaults: { dataset: 'bars', n: 200, noise: 0.3, test: 0.25 }, slow: true, slowText: 'Training a plain network and a ResNet…',
  dataFields: { n: 'Training images', nMin: 120, nMax: 480, nStep: 40, noise: 'Distortion', noiseShort: 'Distortion' },
  mainKind: 'custom', mainAspect: 0.85, mainTitle: (d, p) => `Gradient strength in each layer (first epoch), ${p.depth} conv layers`,
  legend: () => '<span class="sw"><span class="dot" style="background:var(--c1)"></span>plain network</span><span class="sw"><span class="dot" style="background:var(--c0)"></span>ResNet (with skips)</span>',
  readout: () => 'Bars on the left are the layers nearest the input, the ones that suffer most.',
  params: [
    { id: 'depth', label: 'Convolution layers', type: 'range', min: 2, max: 14, step: 2, value: 12 },
    { id: 'w', label: 'Filters per layer', type: 'range', min: 3, max: 6, step: 1, value: 4 },
    { id: 'epochs', label: 'Epochs', type: 'range', min: 2, max: 12, step: 1, value: 6 },
    { id: 'lr', label: 'Learning rate (SGD with momentum)', type: 'range', min: -2.5, max: -1.2, step: 0.1, value: -1.5, log: true }
  ],
  drawMain(g, col, data, p, m) {
    if (!m) return; const ctx = g.ctx, n = m.gp.length, all = m.gp.concat(m.gr).filter((v) => v > 0);
    const lo = Math.log10(Math.min(...all)) - 0.2, hi = Math.log10(Math.max(...all)) + 0.2, L = 44, B = 30, T = 14, ph = g.h - B - T, pw = g.w - L - 10, bw = pw / n;
    ctx.font = '10.5px "IBM Plex Mono", monospace'; ctx.fillStyle = col.muted; ctx.strokeStyle = col.grid;
    for (let e = Math.ceil(lo); e <= hi; e++) { const y = T + ph * (1 - (e - lo) / (hi - lo)); ctx.beginPath(); ctx.moveTo(L, y); ctx.lineTo(L + pw, y); ctx.stroke(); ctx.fillText('1e' + e, 4, y + 3); }
    [[m.gp, col.c1, 0], [m.gr, col.c0, 1]].forEach(([arr, c, j]) => arr.forEach((v, i) => { const hgt = ph * (Math.log10(Math.max(v, 10 ** lo)) - lo) / (hi - lo); ctx.fillStyle = c; ctx.fillRect(L + i * bw + 3 + j * (bw - 6) / 2, T + ph - hgt, (bw - 6) / 2, hgt); }));
    ctx.fillStyle = col.muted; ctx.textAlign = 'center'; for (let i = 0; i < n; i++) ctx.fillText(String(i + 1), L + (i + 0.5) * bw, g.h - 14); ctx.fillText('layer (1 = nearest the input) →', L + pw / 2, g.h - 2); ctx.textAlign = 'left';
  },
  fit(X, p, ctx) {
    const d = ctx.api.data, out = {};
    [['plain', false], ['res', true]].forEach(([nm, skip]) => {
      const net = build(p.depth, p.w, skip, Lab.rng(ctx.seed + 5));
      const h = Lab.CNN.train(net, d.Xtr, d.ytr, { epochs: p.epochs, lr: p.lr, batch: 16, rng: Lab.rng(ctx.seed + 9), Xte: d.Xte, Yte: d.yte, gradStats: true, opt: 'sgd' });
      const g0 = h.grads[0] || []; const conv = net.layers.map((l, i) => l.type === 'conv' ? i : -1).filter((i) => i >= 0);
      out[nm] = { h, g: conv.map((li) => { const s = g0.find((q) => q[0] === li); return s ? s[1] : 0; }) };
    });
    const P = out.plain.h, R = out.res.h;
    return { gp: out.plain.g, gr: out.res.g,
      results: () => `<div class="tiles"><div class="tile"><span class="k">Plain network, test</span><span class="v">${(P.teAcc.at(-1) * 100).toFixed(1)}%</span><span class="s">training ${(P.trAcc.at(-1) * 100).toFixed(0)}%</span></div>` +
        `<div class="tile test"><span class="k">ResNet, test</span><span class="v">${(R.teAcc.at(-1) * 100).toFixed(1)}%</span><span class="s">training ${(R.trAcc.at(-1) * 100).toFixed(0)}%</span></div>` +
        `<div class="tile"><span class="k">Layer-1 gradient, plain</span><span class="v">${out.plain.g[0].toExponential(1)}</span><span class="s">how hard the first layer is pushed</span></div>` +
        `<div class="tile"><span class="k">Layer-1 gradient, ResNet</span><span class="v">${out.res.g[0].toExponential(1)}</span><span class="s">${out.res.g[0] > out.plain.g[0] * 1.5 ? Math.round(out.res.g[0] / out.plain.g[0]) + '× stronger' : 'about the same'}</span></div></div>` +
        `<p class="status">Same data, same depth, same number of weights. The only difference is the skip connections.</p>`,
      info: () => `<h3>The two networks</h3><p class="mono">Plain: input → [conv → ReLU] × ${p.depth} → pool → dense</p><p class="mono">ResNet: input → conv → ReLU → [conv → ReLU → + input of the block] × ${p.depth - 1} → pool → dense</p><p>Each "+" is a skip connection. It adds no weights at all.</p>`,
      charts: [{ title: 'Loss while training', series: [{ label: 'plain', values: P.tr, color: 'c1' }, { label: 'ResNet', values: R.tr, color: 'c0' }], xlabel: 'epoch', yMin: 0, note: '<span class="cls" style="background:var(--c1)"></span>plain <span class="cls" style="background:var(--c0)"></span>ResNet (training loss)' },
               { title: 'Test accuracy while training', series: [{ label: 'plain', values: P.teAcc, color: 'c1' }, { label: 'ResNet', values: R.teAcc, color: 'c0' }], xlabel: 'epoch', yMin: 0, yMax: 1 }],
      second: { title: 'Training loss: plain vs ResNet', aspect: 0.85, draw(g, col) {
        const n = P.tr.length, mx = Math.max(...P.tr, ...R.tr);
        Lab.plotXY(g.ctx, { x: 0, y: 0, w: g.w, h: g.h }, { xr: [1, Math.max(2, n)], yr: [0, mx * 1.05], xlabel: 'epoch', ylabel: 'loss', xticks: [...Array(n).keys()].map((i) => i + 1), xfmt: (v) => v, series: [{ label: 'plain', color: 'c1', dots: true, points: P.tr.map((v, i) => [i + 1, v]) }, { label: 'ResNet', color: 'c0', dots: true, points: R.tr.map((v, i) => [i + 1, v]) }] }, col);
      } } };
  },
  statusText: (d) => `Trained two networks on ${d.Xtr.length} images, tested on ${d.Xte.length}`
});
'''))

# ---------------------------------------------------------------- 4.6
PAGES.append(dict(
id='transfer-learning', num='4.6', level='Plus', task='Reusing knowledge', name='Transfer learning', short='Transfer learning',
lead='Training a vision network from nothing needs lots of pictures. Transfer learning starts from a network already trained on a different task, keeps its filters, and retrains only the last layer for the new job. A handful of examples can then be enough.',
how=[
 'First, a base network is trained on a big task: here, 600 pictures of digits 0–9. Its filters learn general strokes, edges and curves.',
 'For the new task (for example star vs heart) we keep those filters frozen and replace the last layer with a new one that has two outputs.',
 'Only the new last layer is trained, on just a few examples per class.',
 'For comparison, the same network is also trained from scratch on the same few examples, with every weight starting random.',
 'Real systems do the same with networks trained on millions of photos (ImageNet), then fine-tune them for X-rays, plants or factory parts.'],
tries=[
 'Use 3 examples per class. Which approach wins on the test pictures?',
 'Raise to 30 examples per class. Does training from scratch catch up?',
 'Tick "also fine-tune the filters". With very few examples, does unfreezing help or hurt?',
 'Try letters A vs B: the base network has never seen letters. Do digit filters still help?'],
script=r'''
const S = 16;
const TASKS = { stars: { label: 'Star vs heart', names: ['star', 'heart'], make: (k, d, r) => Lab.makeShape(['star', 'heart'][k], S, d, r) },
  letters: { label: 'Letter A vs B', names: ['A', 'B'], make: (k, d, r) => Lab.makeDigit(['A', 'B'][k], S, d, r) },
  rings: { label: 'Ring vs bar', names: ['ring', 'bar'], make: (k, d, r) => Lab.makeShape(['ring', 'bar'][k], S, d, r) } };
const sets = {};
Object.keys(TASKS).forEach((k) => { sets[k] = { label: TASKS[k].label, dim: 0, gen: () => ({ X: [0, 0], y: [0, 0] }), thumb(c, col) { const r = Lab.rng(2); for (let i = 0; i < 4; i++) Lab.drawMap(c, TASKS[k].make(i % 2, 0.4, r), S, S, (i % 2) * 72, Math.floor(i / 2) * 72, 72, 72, { gray: true, lo: 0, hi: 1, frame: false, col }); } }; });
let base = null;
function getBase() {
  if (base) return base;
  const r = Lab.rng(77), D = Lab.makeImages('digits', 600, S, 0.6, r);
  base = Lab.CNN.create([['conv', 6, 3], ['relu'], ['pool'], ['conv', 12, 3], ['relu'], ['pool'], ['dense', 10]], { c: 1, h: S, w: S }, r);
  const h = Lab.CNN.train(base, D.X.slice(0, 500), D.y.slice(0, 500), { epochs: 5, lr: 0.005, batch: 16, rng: r, Xte: D.X.slice(500), Yte: D.y.slice(500) });
  base.acc = h.teAcc.at(-1); return base;
}
function headed(src, freeze, r) {
  const net = src ? Lab.CNN.cloneNet(src) : Lab.CNN.create([['conv', 6, 3], ['relu'], ['pool'], ['conv', 12, 3], ['relu'], ['pool'], ['dense', 10]], { c: 1, h: S, w: S }, r);
  const last = net.layers.length - 1, fresh = Lab.CNN.create([['dense', 2]], net.shapes[last], r).layers[0];
  fresh.from = [last]; net.layers[last] = fresh; net.shapes[last + 1] = fresh.out;
  net.layers.forEach((l, i) => { l.frozen = freeze && i < last; });
  return net;
}
let ex = null;
Lab.unsup({ id: 'transfer-learning', sets, defaults: { dataset: 'letters', n: 3, noise: 0.5 }, slow: true, slowText: 'Training (the first run also trains the digit base network)…',
  dataFields: { n: 'Examples per class', nMin: 1, nMax: 40, nStep: 1, nShort: 'Examples per class', noise: 'Distortion', noiseShort: 'Distortion', hide: ['test'] },
  mainKind: 'custom', mainAspect: 0.62, mainTitle: (d, p) => 'The only training examples the new task gets',
  legend: () => '<span class="sw">Test: 120 new pictures. <span class="dot" style="background:var(--good)"></span> right <span class="dot" style="background:var(--bad)"></span> wrong (transfer model)</span>',
  readout: () => 'Both models see exactly these examples.',
  params: [
    { id: 'epochs', label: 'Epochs', type: 'range', min: 5, max: 80, step: 5, value: 40 },
    { id: 'lr', label: 'Learning rate (Adam)', type: 'range', min: -3, max: -1.5, step: 0.1, value: -2.3, log: true },
    { id: 'unfreeze', label: 'Also fine-tune the filters (unfreeze the base)', type: 'check', value: false }
  ],
  drawMain(g, col) {
    if (!ex) return; const ctx = g.ctx, K = 2, per = ex.n, cols = Math.min(per, 10), sz = Math.min(72, Math.floor((g.w - 70) / cols) - 4), rows = Math.ceil(per / cols);
    let y = 6; ctx.font = '12px "IBM Plex Sans", sans-serif';
    for (let k = 0; k < K; k++) {
      ctx.fillStyle = col.ink; ctx.fillText(ex.names[k], 4, y + 14);
      ex.X.forEach((t, i) => { if (ex.y[i] !== k) return; const j = Math.floor(i / K); Lab.drawMap(ctx, t.d, S, S, 64 + (j % cols) * (sz + 4), y + Math.floor(j / cols) * (sz + 4), sz, sz, { gray: true, lo: 0, hi: 1, col }); });
      y += rows * (sz + 4) + 14;
    }
  },
  fit(X, p, ctx) {
    const T = TASKS[ctx.key], r = Lab.rng(ctx.seed), b = getBase(), Xtr = [], ytr = [], Xte = [], yte = [];
    for (let i = 0; i < 2 * ctx.n; i++) { Xtr.push({ c: 1, h: S, w: S, d: T.make(i % 2, 0.3 + ctx.noise, r) }); ytr.push(i % 2); }
    const r2 = Lab.rng(999); for (let i = 0; i < 120; i++) { Xte.push({ c: 1, h: S, w: S, d: T.make(i % 2, 0.3 + ctx.noise, r2) }); yte.push(i % 2); }
    ex = { X: Xtr, y: ytr, n: ctx.n, names: T.names };
    const tl = headed(b, !p.unfreeze, Lab.rng(ctx.seed + 1)), sc = headed(null, false, Lab.rng(ctx.seed + 1));
    const o = { epochs: p.epochs, lr: p.lr, batch: 8, Xte, Yte: yte };
    const hT = Lab.CNN.train(tl, Xtr, ytr, Object.assign({ rng: Lab.rng(ctx.seed + 3) }, o)), hS = Lab.CNN.train(sc, Xtr, ytr, Object.assign({ rng: Lab.rng(ctx.seed + 3) }, o));
    const trainable = (net) => net.layers.reduce((a, l) => a + (l.W && !l.frozen ? l.W.length + l.b.length : 0), 0);
    const preds = Xte.map((x) => Lab.argmax(Lab.CNN.predict(tl, x)));
    return {
      results: () => `<div class="tiles"><div class="tile test"><span class="k">Transfer, test accuracy</span><span class="v">${(hT.teAcc.at(-1) * 100).toFixed(0)}%</span><span class="s">${trainable(tl)} weights trained</span></div>` +
        `<div class="tile"><span class="k">From scratch, test accuracy</span><span class="v">${(hS.teAcc.at(-1) * 100).toFixed(0)}%</span><span class="s">${trainable(sc)} weights trained</span></div>` +
        `<div class="tile"><span class="k">Examples used</span><span class="v">${2 * ctx.n}</span><span class="s">${ctx.n} per class</span></div>` +
        `<div class="tile"><span class="k">Base network</span><span class="v">${(b.acc * 100).toFixed(0)}%</span><span class="s">its accuracy on digits</span></div></div>` +
        `<p class="status">Guessing gives 50%. ${hT.teAcc.at(-1) > hS.teAcc.at(-1) + 0.03 ? 'The reused filters help here.' : hS.teAcc.at(-1) > hT.teAcc.at(-1) + 0.03 ? 'Here the digit filters do not fit the new task well.' : 'Both end up close.'}</p>`,
      info: () => `<h3>What was reused</h3><p>The two convolution layers (6 and 12 filters) come from the digit network${p.unfreeze ? ' and are fine-tuned' : ' and stay frozen'}. Only the new final layer, 2 outputs, ${p.unfreeze ? 'and the filters are' : 'is'} trained on the ${2 * ctx.n} examples.</p>`,
      charts: [{ title: 'Test accuracy while training', series: [{ label: 'transfer', values: hT.teAcc, color: 'c0' }, { label: 'scratch', values: hS.teAcc, color: 'c1' }], xlabel: 'epoch', yMin: 0.3, yMax: 1, note: '<span class="cls" style="background:var(--c0)"></span>transfer <span class="cls" style="background:var(--c1)"></span>from scratch' }],
      second: { title: 'Test pictures and the transfer model\'s answers', aspect: 0.62, draw(g, col) {
        const per = 12, sz = Math.floor((g.w - 4) / per) - 4, ctx = g.ctx;
        for (let i = 0; i < Math.min(Xte.length, per * Math.floor((g.h) / (sz + 18))); i++) {
          const x0 = 2 + (i % per) * (sz + 4), y0 = 2 + Math.floor(i / per) * (sz + 18);
          Lab.drawMap(ctx, Xte[i].d, S, S, x0, y0, sz, sz, { gray: true, lo: 0, hi: 1, frame: false, col });
          ctx.strokeStyle = preds[i] === yte[i] ? col.good : col.bad; ctx.lineWidth = 2.5; ctx.strokeRect(x0 + 1, y0 + 1, sz - 2, sz - 2);
          ctx.fillStyle = col.muted; ctx.font = '10px "IBM Plex Sans", sans-serif'; ctx.textAlign = 'center'; ctx.fillText(T.names[preds[i]], x0 + sz / 2, y0 + sz + 11); ctx.textAlign = 'left';
        }
      } } };
  },
  statusText: () => 'Trained both models, tested on 120 new pictures'
});
'''))
