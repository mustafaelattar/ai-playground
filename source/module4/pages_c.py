PAGES = []

# ---------------------------------------------------------------- 4.7
PAGES.append(dict(
id='object-detection', num='4.7', level='Plus', task='Finding many objects', name='Object detection (YOLO-style)', short='Object detection',
lead='A detector does not give one answer for the whole picture. It splits the picture into a grid, and every cell proposes boxes with a class and a confidence. Most proposals are junk or duplicates, so two clean-up steps decide what you finally see: a confidence threshold, then non-max suppression.',
how=[
 'The picture is divided into a grid (here 8 × 8). The cell that contains an object\'s centre is responsible for it.',
 'Each cell outputs candidate boxes: position, size, class and a confidence between 0 and 1.',
 'Step 1, threshold: throw away boxes whose confidence is below the threshold.',
 'Step 2, non-max suppression (NMS): sort the remaining boxes by confidence. Keep the best one, delete every other box of the same class that overlaps it too much (IoU above the limit), and repeat.',
 'IoU (intersection over union) = overlap area ÷ combined area. 1 means the same box, 0 means no overlap.',
 'Note: to keep this lab fast, the candidate boxes come from a simulated detector (true objects plus realistic noise), not a trained network. The clean-up steps are exactly the real ones.'],
tries=[
 'Turn NMS off. How many boxes sit on each object? Turn it back on.',
 'Raise the threshold to 0.9: precision goes up, but which objects disappear?',
 'Set the IoU limit to 0.1 on the crowded scenes. Why do neighbouring objects vanish?',
 'Switch to the sloppy detector and find the threshold that gives the best balance in the precision–recall chart.'],
script=r'''
const KIND = ['circle', 'square', 'triangle'];
const sets = { few: { label: 'A few objects', dim: 0, objs: [2, 3], sz: [0.12, 0.2] }, crowded: { label: 'Crowded scene', dim: 0, objs: [6, 9], sz: [0.08, 0.14] }, small: { label: 'Tiny objects', dim: 0, objs: [3, 5], sz: [0.05, 0.08] } };
Object.keys(sets).forEach((k) => { sets[k].gen = () => ({ X: [0, 0], y: [0, 0] }); sets[k].thumb = (c, col) => { const sc = scene(sets[k], Lab.rng(3)); drawScene(c, sc, 0, 0, 144, col); }; });
const iou = (a, b) => { const x1 = Math.max(a.x, b.x), y1 = Math.max(a.y, b.y), x2 = Math.min(a.x + a.w, b.x + b.w), y2 = Math.min(a.y + a.h, b.y + b.h), i = Math.max(0, x2 - x1) * Math.max(0, y2 - y1); return i / (a.w * a.h + b.w * b.h - i || 1); };
function scene(S, r) {
  const n = S.objs[0] + Math.floor(r() * (S.objs[1] - S.objs[0] + 1)), objs = [];
  for (let t = 0; objs.length < n && t < 200; t++) { const s = S.sz[0] + r() * (S.sz[1] - S.sz[0]), o = { x: r() * (1 - s), y: r() * (1 - s), w: s, h: s, k: Math.floor(r() * 3) }; if (objs.every((q) => iou(q, o) < 0.05)) objs.push(o); }
  return { objs };
}
function drawScene(ctx, sc, x0, y0, W, col) {
  ctx.fillStyle = col.plot; ctx.fillRect(x0, y0, W, W);
  sc.objs.forEach((o) => { ctx.fillStyle = Lab.kcol(o.k + 3, 0.85); Lab.drawShape(ctx, KIND[o.k], x0 + (o.x + o.w / 2) * W, y0 + (o.y + o.h / 2) * W, o.w * W / 2, 0); });
}
function detect(sc, q, r) {
  const sd = q === 'good' ? 0.06 : 0.18, c0 = q === 'good' ? 0.82 : 0.6, cands = [];
  sc.objs.forEach((o, oi) => { const m = 3 + Math.floor(r() * 3); for (let j = 0; j < m; j++) {
    const jx = Lab.gauss(r) * sd, jy = Lab.gauss(r) * sd, js = Math.exp(Lab.gauss(r) * sd), err = Math.abs(jx) + Math.abs(jy) + Math.abs(Math.log(js));
    cands.push({ x: o.x + jx * o.w, y: o.y + jy * o.h, w: o.w * js, h: o.h * js, k: r() < (q === 'good' ? 0.95 : 0.8) ? o.k : Math.floor(r() * 3), conf: Math.max(0.02, Math.min(0.99, c0 + 0.12 * Lab.gauss(r) - err)), obj: oi }); } });
  const fp = q === 'good' ? 4 : 9;
  for (let j = 0; j < fp; j++) { const s = 0.06 + r() * 0.15; cands.push({ x: r() * (1 - s), y: r() * (1 - s), w: s, h: s, k: Math.floor(r() * 3), conf: 0.03 + r() * (q === 'good' ? 0.5 : 0.75), obj: -1 }); }
  return cands;
}
function clean(c, p) {
  let b = c.filter((x) => x.conf >= p.thr).sort((a, z) => z.conf - a.conf);
  if (!p.nms) return b;
  const keep = []; b.forEach((x) => { if (keep.every((k) => k.k !== x.k || iou(k, x) <= p.iou)) keep.push(x); }); return keep;
}
function score(sc, boxes) {
  const used = new Set(); let tp = 0;
  boxes.forEach((b) => { let best = -1, bi = 0.5; sc.objs.forEach((o, i) => { if (used.has(i) || o.k !== b.k) return; const v = iou(o, b); if (v >= bi) { bi = v; best = i; } }); if (best >= 0) { used.add(best); tp++; b.tp = true; } else b.tp = false; });
  return { tp, fp: boxes.length - tp, n: sc.objs.length };
}
function drawBoxes(ctx, boxes, x0, y0, W, col, labels) {
  boxes.forEach((b) => { ctx.strokeStyle = Lab.kcol(b.k + 3, labels ? 1 : 0.25 + 0.75 * b.conf); ctx.lineWidth = labels ? 2.5 : 1.3; ctx.strokeRect(x0 + b.x * W, y0 + b.y * W, b.w * W, b.h * W);
    if (labels) { const t = `${KIND[b.k]} ${Math.round(b.conf * 100)}%`; ctx.font = '11px "IBM Plex Sans", sans-serif'; const tw = ctx.measureText(t).width + 6; ctx.fillStyle = Lab.kcol(b.k + 3, 1); ctx.fillRect(x0 + b.x * W, y0 + b.y * W - 15, tw, 15); ctx.fillStyle = '#fff'; ctx.fillText(t, x0 + b.x * W + 3, y0 + b.y * W - 4); } });
}
let SC = [];
Lab.unsup({ id: 'object-detection', sets, defaults: { dataset: 'few' }, auto: true,
  dataFields: { hide: ['n', 'noise', 'test'] },
  mainKind: 'custom', mainAspect: 1, mainTitle: (d, p) => `Scene ${p.scene + 1} of 20: final detections`,
  legend: () => KIND.map((k, i) => `<span class="sw"><span class="dot" style="background:var(--k${i + 3})"></span>${k}</span>`).join(''),
  readout: () => 'Boxes with a label survived both clean-up steps.',
  params: [
    { id: 'thr', label: 'Confidence threshold', type: 'range', min: 0.05, max: 0.95, step: 0.05, value: 0.5, live: true },
    { id: 'nms', label: 'Non-max suppression', type: 'check', value: true, live: true },
    { id: 'iou', label: 'NMS overlap limit (IoU)', type: 'range', min: 0.1, max: 0.9, step: 0.05, value: 0.45, live: true, when: (p) => p.nms },
    { id: 'quality', label: 'Detector', type: 'select', value: 'good', options: [['good', 'Good: tight boxes, few false alarms'], ['sloppy', 'Sloppy: loose boxes, many false alarms']] },
    { id: 'grid', label: 'Show the 8 × 8 grid', type: 'check', value: true, live: true },
    { id: 'scene', label: 'Scene', type: 'range', min: 0, max: 19, step: 1, value: 0, live: true, show: (v) => (v + 1) + ' / 20' }
  ],
  drawMain(g, col, data, p) {
    if (!SC.length) return; const s = SC[p.scene], W = Math.min(g.w, g.h), x0 = (g.w - W) / 2, ctx = g.ctx;
    drawScene(ctx, s.sc, x0, 0, W, col);
    if (p.grid) { ctx.strokeStyle = col.grid; ctx.lineWidth = 1; ctx.beginPath(); for (let i = 1; i < 8; i++) { ctx.moveTo(x0 + i * W / 8, 0); ctx.lineTo(x0 + i * W / 8, W); ctx.moveTo(x0, i * W / 8); ctx.lineTo(x0 + W, i * W / 8); } ctx.stroke();
      s.sc.objs.forEach((o) => { const cx = Math.floor((o.x + o.w / 2) * 8), cy = Math.floor((o.y + o.h / 2) * 8); ctx.fillStyle = Lab.kcol(o.k + 3, 0.12); ctx.fillRect(x0 + cx * W / 8, cy * W / 8, W / 8, W / 8); }); }
    drawBoxes(ctx, clean(s.c, p), x0, 0, W, col, true);
  },
  fit(X, p, ctx) {
    const r = Lab.rng(ctx.seed); SC = [];
    for (let i = 0; i < 20; i++) { const sc = scene(ctx.set, r); SC.push({ sc, c: detect(sc, p.quality, r) }); }
    let lastP = p;
    const totals = (pp) => { let tp = 0, fp = 0, n = 0; SC.forEach((s) => { const v = score(s.sc, clean(s.c, pp)); tp += v.tp; fp += v.fp; n += v.n; }); return { prec: tp / Math.max(1, tp + fp), rec: tp / n, tp, fp, n }; };
    return {
      results(data, pp) {
        lastP = Object.assign({}, pp); const s = SC[pp.scene], above = s.c.filter((b) => b.conf >= pp.thr).length, fin = clean(s.c, pp), v = score(s.sc, fin), T = totals(pp);
        return `<div class="tiles"><div class="tile"><span class="k">Candidate boxes</span><span class="v">${s.c.length}</span><span class="s">${above} pass the threshold</span></div>` +
          `<div class="tile"><span class="k">After NMS</span><span class="v">${fin.length}</span><span class="s">${pp.nms ? 'duplicates removed' : 'NMS is off'}</span></div>` +
          `<div class="tile test"><span class="k">Objects found (this scene)</span><span class="v">${v.tp} / ${v.n}</span><span class="s">${v.fp} wrong or duplicate box${v.fp === 1 ? '' : 'es'}</span></div>` +
          `<div class="tile test"><span class="k">All 20 scenes</span><span class="v" style="font-size:16px">P ${(T.prec * 100).toFixed(0)}% · R ${(T.rec * 100).toFixed(0)}%</span><span class="s">precision: boxes that are right; recall: objects found</span></div></div>` +
          `<p class="status">A box counts as right when its class matches and it overlaps a real object with IoU ≥ 0.5.</p>`;
      },
      info() { return `<h3>IoU in one line</h3><p>IoU = overlap area ÷ (area A + area B − overlap). Two boxes of the same object usually have IoU above 0.5; two neighbouring objects usually below 0.3. The NMS limit decides which is which.</p>`; },
      get charts() { const pts = [], rec = []; for (let t = 0.05; t <= 0.951; t += 0.05) { const T = totals(Object.assign({}, lastP, { thr: t })); pts.push([t, T.prec]); rec.push([t, T.rec]); }
        return [{ title: 'Precision and recall vs threshold (all 20 scenes)', xy: true, xr: [0, 1], yr: [0, 1], xlabel: 'threshold', series: [{ points: pts, color: 'c0' }, { points: rec, color: 'c1' }], dots: [{ x: lastP.thr, y: totals(lastP).prec, color: 'c0' }, { x: lastP.thr, y: totals(lastP).rec, color: 'c1' }], note: '<span class="cls" style="background:var(--c0)"></span>precision <span class="cls" style="background:var(--c1)"></span>recall' }]; },
      second: { title: 'Every candidate box the detector proposed', aspect: 1, draw(g, col, data, pp) {
        const s = SC[pp.scene], W = Math.min(g.w, g.h), x0 = (g.w - W) / 2; drawScene(g.ctx, s.sc, x0, 0, W, col); drawBoxes(g.ctx, s.c, x0, 0, W, col, false);
      } } };
  },
  statusText: () => 'Detected objects in 20 scenes'
});
'''))

# ---------------------------------------------------------------- 4.8
PAGES.append(dict(
id='segmentation', num='4.8', level='Stretch', task='Labelling every pixel', name='Image segmentation (U-Net)', short='Segmentation (U-Net)',
lead='Segmentation gives a class to every single pixel: this pixel is road, this one is car. A U-Net first shrinks the picture to understand what is in it, then grows it back to full size to say where. Skip links carry the fine detail across the U.',
how=[
 'Encoder (left side of the U): convolution and pooling shrink the picture to a small map that knows what is there.',
 'Decoder (right side): upsampling grows the map back to the full size so there is one answer per pixel.',
 'Skip links copy the early, detailed maps straight across to the decoder. Without them the decoder has to guess where the edges were, and boundaries come out blurry.',
 'Every pixel gets a probability for each class (sky, road, car, plant), and the loss is averaged over all pixels.',
 'This lab trains on small 16 × 16 street scenes, so it runs in your browser in a few seconds.'],
tries=[
 'Train the U-Net, then the same network without skip links. Compare the car edges.',
 'Try "pixel only": it sees one pixel at a time with no neighbours. What does it get wrong?',
 'Scroll through test scenes. Which class has the lowest IoU, and why might small cars be hard?',
 'Give it only 60 training scenes. Does it still learn the sky?'],
script=r'''
const S = 16, NAMES = ['sky', 'road', 'car', 'plant'], PAL = [[110, 170, 230], [105, 105, 110], [220, 60, 50], [60, 150, 70]];
function street(r, clutter) {
  const img = new Float32Array(3 * S * S), lab = new Array(S * S).fill(0), hz = 5 + Math.floor(r() * 4);
  for (let y = 0; y < S; y++) for (let x = 0; x < S; x++) { const i = y * S + x; if (y >= hz) { const half = (y - hz + 2) * 0.9; lab[i] = Math.abs(x - S / 2) <= half ? 1 : 3; } }
  const trees = 1 + Math.floor(r() * 3); for (let t = 0; t < trees; t++) { const cx = r() * S, cy = hz - 1 + r() * 2, R = 1.5 + r() * 2; for (let y = 0; y < S; y++) for (let x = 0; x < S; x++) if (Math.hypot(x + 0.5 - cx, y + 0.5 - cy) < R) lab[y * S + x] = 3; }
  const cars = 1 + Math.floor(r() * 2); for (let c = 0; c < cars; c++) { const w = 3 + Math.floor(r() * 3), h = 2 + Math.floor(r() * 2), y0 = Math.min(S - h, hz + 2 + Math.floor(r() * (S - hz - 3))), x0 = Math.floor(S / 2 - w / 2 + (r() - 0.5) * 8); for (let y = y0; y < y0 + h; y++) for (let x = x0; x < x0 + w; x++) if (x >= 0 && x < S) lab[y * S + x] = 2; }
  const carCol = [r(), r(), r()].map((v) => 0.5 + 0.5 * v);
  for (let i = 0; i < S * S; i++) { const k = lab[i]; for (let c = 0; c < 3; c++) { let v = PAL[k][c] / 255; if (k === 2) v = c === 0 ? carCol[0] : v * 0.4 + carCol[c] * 0.3; if (k === 0) v += (Math.floor(i / S) / S) * 0.15; img[c * S * S + i] = Math.min(1, Math.max(0, v + (r() - 0.5) * (0.15 + 0.5 * clutter))); } }
  return { x: { c: 3, h: S, w: S, d: img }, y: lab };
}
const sets = { street: { label: 'Street scenes', dim: 0, gen(n, s, r) { const X = [], y = []; for (let i = 0; i < n; i++) { const e = street(r, s); X.push(e.x); y.push(e.y); } return { X, y }; },
  thumb(c, col) { const r = Lab.rng(5); for (let i = 0; i < 4; i++) Lab.drawRGB(c, street(r, 0.2).x, (i % 2) * 72, Math.floor(i / 2) * 72, 72, 72); } } };
function arch(kind, f, r) {
  if (kind === 'pixel') return Lab.CNN.create([['conv', f, 1], ['relu'], ['conv', f, 1], ['relu'], ['conv', 4, 1]], { c: 3, h: S, w: S }, r);
  const spec = [['conv', f, 3], ['relu'], ['pool'], ['conv', 2 * f, 3], ['relu'], ['up']];
  if (kind === 'unet') spec.push(['concat', 2]);
  spec.push(['conv', f, 3], ['relu'], ['conv', 4, 1]);
  return Lab.CNN.create(spec, { c: 3, h: S, w: S }, r);
}
function seg(net, x) { const o = Lab.CNN.forward(net, x).pop(), n = S * S, out = []; for (let i = 0; i < n; i++) { let b = 0; for (let k = 1; k < 4; k++) if (o.d[k * n + i] > o.d[b * n + i]) b = k; out.push(b); } return out; }
function drawLab(ctx, lab, x0, y0, W, alpha) { const c = W / S; for (let i = 0; i < S * S; i++) { const k = lab[i]; ctx.fillStyle = Lab.kcol([6, 7, 1, 3][k], alpha); ctx.fillRect(x0 + (i % S) * c, y0 + Math.floor(i / S) * c, c + 0.5, c + 0.5); } }
let M = null, D = null;
Lab.unsup({ id: 'segmentation', sets, defaults: { dataset: 'street', n: 140, noise: 0.2, test: 0.2 }, slow: true, slowText: 'Training the segmentation network in your browser…',
  dataFields: { n: 'Training scenes', nMin: 60, nMax: 300, nStep: 20, noise: 'Clutter', noiseShort: 'Clutter' },
  mainKind: 'custom', mainAspect: 1, mainTitle: (d, p) => `Test scene ${p.idx + 1}: the network's labels`,
  legend: () => NAMES.map((n, i) => `<span class="sw"><span class="dot" style="background:var(--k${[6, 7, 1, 3][i]})"></span>${n}</span>`).join(''),
  readout: () => 'Left: the prediction over the picture. Right: the correct labels.',
  params: [
    { id: 'arch', label: 'Network', type: 'select', value: 'unet', options: [['unet', 'U-Net (encoder–decoder with skip links)'], ['encdec', 'Encoder–decoder, no skip links'], ['pixel', 'Pixel only (no neighbours, 1 × 1 filters)']] },
    { id: 'f', label: 'Filters in the first layer', type: 'range', min: 4, max: 10, step: 2, value: 6 },
    { id: 'epochs', label: 'Epochs', type: 'range', min: 2, max: 14, step: 1, value: 7 },
    { id: 'lr', label: 'Learning rate (Adam)', type: 'range', min: -3, max: -1.7, step: 0.1, value: -2.2, log: true },
    { id: 'show', label: 'Main view', type: 'select', value: 'over', live: true, options: [['over', 'Labels over the picture'], ['labels', 'Labels only'], ['input', 'Picture only']] },
    { id: 'idx', label: 'Test scene', type: 'range', min: 0, max: 19, step: 1, value: 0, live: true, show: (v) => v + 1 }
  ],
  drawMain(g, col, data, p) {
    if (!M) return; const i = Math.min(p.idx, D.Xte.length - 1), W = Math.min(g.w, g.h), x0 = (g.w - W) / 2;
    if (p.show !== 'labels') Lab.drawRGB(g.ctx, D.Xte[i], x0, 0, W, W); else { g.ctx.fillStyle = col.plot; g.ctx.fillRect(x0, 0, W, W); }
    if (p.show !== 'input') drawLab(g.ctx, M.pred[i], x0, 0, W, p.show === 'over' ? 0.7 : 1);
  },
  fit(X, p, ctx) {
    D = ctx.api.data; const net = arch(p.arch, p.f, ctx.rng);
    const hist = Lab.CNN.train(net, D.Xtr, D.ytr, { epochs: p.epochs, lr: p.lr, batch: 8, rng: ctx.rng, Xte: D.Xte, Yte: D.yte, seg: true });
    const pred = D.Xte.map((x) => seg(net, x));
    const inter = [0, 0, 0, 0], uni = [0, 0, 0, 0]; pred.forEach((pr, j) => pr.forEach((k, i) => { const t = D.yte[j][i]; if (k === t) inter[k]++; uni[k]++; if (k !== t) uni[t]++; }));
    const nW = net.layers.reduce((a, l) => a + (l.W ? l.W.length + l.b.length : 0), 0);
    return M = { pred,
      results: () => `<div class="tiles"><div class="tile test"><span class="k">Pixel accuracy, test</span><span class="v">${(hist.teAcc.at(-1) * 100).toFixed(1)}%</span><span class="s">${D.Xte.length} unseen scenes</span></div><div class="tile"><span class="k">Pixel accuracy, training</span><span class="v">${(hist.trAcc.at(-1) * 100).toFixed(1)}%</span><span class="s">${nW} weights</span></div></div>` +
        `<h3>IoU per class (test)</h3><div class="probs">${NAMES.map((n, k) => { const v = uni[k] ? inter[k] / uni[k] : 0; return `<div class="pr"><span>${n}</span><span class="tr"><span style="width:${(v * 100).toFixed(0)}%"></span></span><span class="n">${(v * 100).toFixed(0)}%</span></div>`; }).join('')}</div>` +
        `<p class="status">IoU = pixels labelled right ÷ pixels that are this class in either the answer or the truth. Big easy classes score high; small cars are the real test.</p>`,
      info: () => `<h3>This network</h3><p class="mono">${p.arch === 'pixel' ? 'each pixel → 1×1 conv → 1×1 conv → 4 class scores' : `16×16 → conv ${p.f} → pool 8×8 → conv ${2 * p.f} → up 16×16 → ${p.arch === 'unet' ? `<b>join the 16×16 maps from the start (skip link)</b> → ` : ''}conv ${p.f} → 4 class scores per pixel`}</p>`,
      charts: [{ title: 'Pixel accuracy while training', series: [{ label: 'training', values: hist.trAcc, color: 'c0' }, { label: 'test', values: hist.teAcc, color: 'c1' }], xlabel: 'epoch', yMin: 0.4, yMax: 1, note: '<span class="cls" style="background:var(--c0)"></span>training <span class="cls" style="background:var(--c1)"></span>test' }],
      second: { title: 'The correct labels', aspect: 1, draw(g, col, data, pp) { const i = Math.min(pp.idx, D.Xte.length - 1), W = Math.min(g.w, g.h); drawLab(g.ctx, D.yte[i], (g.w - W) / 2, 0, W, 1); } } };
  },
  statusText: (d) => `Trained on ${d.Xtr.length} scenes, tested on ${d.Xte.length}`
});
'''))

# ---------------------------------------------------------------- 4.9
PAGES.append(dict(
id='saliency', num='4.9', level='Plus', task='Why did it say that?', name='What CNNs see (saliency, Grad-CAM, occlusion)', short='Saliency and Grad-CAM',
lead='A network that says "triangle" might be looking at the triangle, or at some speck of clutter that happened to come with triangles. Heatmaps show which pixels drove the decision, so you can check that it is right for the right reason.',
how=[
 'Gradient saliency: ask how much the "triangle" score would change if each pixel changed a little. Pixels with a big effect glow.',
 'Grad-CAM: take the last convolution layer, weight each feature map by how much it pushes the chosen class, and add them up. The result is coarse but easy to read.',
 'Occlusion: cover one patch of the picture with black, see how much the confidence drops, and repeat for every position. Big drops mean that patch mattered.',
 'You can also click on the picture to place your own black patch and watch the prediction change.'],
tries=[
 'Compare the three methods on the same test picture. Do they agree on where the shape is?',
 'Click to cover the shape itself with your patch. How far does the confidence fall? Now cover a bit of clutter.',
 'Make the occlusion patch bigger. The map gets blurrier but steadier. Why?',
 'Find a test picture the network gets wrong. Where was it looking?'],
script=r'''
const S = 16;
const sets = { clutter: { label: 'Shapes in clutter', dim: 0, gen: (n, s, r) => Lab.makeImages('clutter', n, S, 0.3 + s, r), thumb: Lab.imageThumb('clutter') },
  shapes: { label: 'Clean shapes', dim: 0, gen: (n, s, r) => Lab.makeImages('shapes', n, S, 0.3 + s, r), thumb: Lab.imageThumb('shapes') } };
let net = null, D = null, names = null, patch = null, lay = null;
function current(p) { const x = D.Xte[Math.min(p.idx, D.Xte.length - 1)], d = Float32Array.from(x.d); if (patch) for (let y = 0; y < S; y++) for (let xx = 0; xx < S; xx++) if (Math.abs(xx - patch.x) <= (p.size - 1) / 2 && Math.abs(y - patch.y) <= (p.size - 1) / 2) d[y * S + xx] = 0; return { c: 1, h: S, w: S, d }; }
function heat(p, x) {
  const pr = Lab.CNN.predict(net, x), k = Lab.argmax(pr), hm = new Float32Array(S * S);
  if (p.method === 'grad') { const g = Lab.CNN.inputGrad(net, x, k).g; for (let i = 0; i < hm.length; i++) hm[i] = Math.abs(g[i]); }
  else if (p.method === 'gradcam') {
    const r = Lab.CNN.inputGrad(net, x, k, false, true), A = r.outs[5], G = r.g[5], n = A.h * A.w;
    const cam = new Float32Array(n); for (let c = 0; c < A.c; c++) { let a = 0; for (let i = 0; i < n; i++) a += G[c * n + i]; a /= n; for (let i = 0; i < n; i++) cam[i] += a * A.d[c * n + i]; }
    const f = S / A.w; for (let y = 0; y < S; y++) for (let xx = 0; xx < S; xx++) hm[y * S + xx] = Math.max(0, cam[Math.floor(y / f) * A.w + Math.floor(xx / f)]);
  } else {
    const base = pr[k], half = (p.size - 1) / 2;
    for (let cy = 0; cy < S; cy++) for (let cx = 0; cx < S; cx++) { const d = Float32Array.from(x.d); for (let y = 0; y < S; y++) for (let xx = 0; xx < S; xx++) if (Math.abs(xx - cx) <= half && Math.abs(y - cy) <= half) d[y * S + xx] = 0; hm[cy * S + cx] = Math.max(0, base - Lab.CNN.predict(net, { c: 1, h: S, w: S, d })[k]); }
  }
  return { hm, pr, k };
}
function overlay(ctx, x, hm, x0, y0, W, a, col) {
  Lab.drawMap(ctx, x.d, S, S, x0, y0, W, W, { gray: true, lo: 0, hi: 1, col });
  const mx = Math.max(...hm) || 1, c = W / S;
  for (let i = 0; i < S * S; i++) { const v = hm[i] / mx; if (v < 0.05) continue; ctx.fillStyle = `rgba(255,${Math.round(200 - 170 * v)},0,${(a * v).toFixed(3)})`; ctx.fillRect(x0 + (i % S) * c, y0 + Math.floor(i / S) * c, c + 0.5, c + 0.5); }
}
Lab.unsup({ id: 'saliency', sets, defaults: { dataset: 'clutter', n: 500, noise: 0.3, test: 0.2 }, slow: true, slowText: 'Training the CNN to explain…',
  dataFields: { n: 'Training images', nMin: 200, nMax: 1000, nStep: 100, noise: 'Distortion', noiseShort: 'Distortion' },
  mainKind: 'custom', mainAspect: 1, mainTitle: (d, p) => `Test picture ${p.idx + 1} with the heatmap (click to place a black patch)`,
  legend: () => '<span class="sw"><span class="dot" style="background:#ffb000"></span>mattered a little</span><span class="sw"><span class="dot" style="background:#ff2000"></span>mattered most</span><button class="btn" type="button" id="unpatch">Remove my patch</button>',
  readout: () => patch ? 'Your patch is covering part of the picture.' : 'Click the picture to cover a patch.',
  params: [
    { id: 'epochs', label: 'Epochs', type: 'range', min: 2, max: 12, step: 1, value: 6 },
    { id: 'method', label: 'Explanation method', type: 'select', value: 'gradcam', live: true, options: [['grad', 'Gradient saliency (pixel by pixel)'], ['gradcam', 'Grad-CAM (last conv layer)'], ['occl', 'Occlusion (cover and measure)']] },
    { id: 'size', label: 'Patch size (occlusion and click)', type: 'range', min: 1, max: 7, step: 2, value: 3, live: true, show: (v) => v + ' × ' + v },
    { id: 'idx', label: 'Test picture', type: 'range', min: 0, max: 39, step: 1, value: 0, live: true, show: (v) => v + 1, onChange() { patch = null; } },
    { id: 'alpha', label: 'Heatmap strength', type: 'range', min: 0, max: 1, step: 0.1, value: 0.7, live: true }
  ],
  drawMain(g, col, data, p) { if (!net) return; const x = current(p), h = heat(p, x), W = Math.min(g.w, g.h), x0 = (g.w - W) / 2; lay = { x0, W }; overlay(g.ctx, x, h.hm, x0, 0, W, p.alpha, col);
    if (patch) { g.ctx.strokeStyle = col.accent; g.ctx.lineWidth = 2; const c = W / S, hs = (p.size - 1) / 2; g.ctx.strokeRect(x0 + (patch.x - hs) * c, (patch.y - hs) * c, p.size * c, p.size * c); } },
  pointer(type, e) { if (e.view !== 'main' || type !== 'pointerdown' || !lay) return; const x = Math.floor((e.x - lay.x0) / lay.W * S), y = Math.floor(e.y / lay.W * S); if (x < 0 || y < 0 || x >= S || y >= S) return; patch = { x, y }; return 'results'; },
  fit(X, p, ctx) {
    D = ctx.api.data; names = Lab.IMAGE_SETS[ctx.key].names; patch = null;
    net = Lab.CNN.create([['conv', 6, 3], ['relu'], ['pool'], ['conv', 10, 3], ['relu'], ['pool'], ['dense', 4]], { c: 1, h: S, w: S }, ctx.rng);
    const hist = Lab.CNN.train(net, D.Xtr, D.ytr, { epochs: p.epochs, lr: 0.005, batch: 16, rng: ctx.rng, Xte: D.Xte, Yte: D.yte });
    if (!ctx.api._wired) { ctx.api._wired = true; document.addEventListener('click', (e) => { if (e.target.id === 'unpatch') { patch = null; ctx.api.redraw(); ctx.api.results(); } }); }
    return {
      results(data, pp) {
        const x = current(pp), pr = Lab.CNN.predict(net, x), t = D.yte[Math.min(pp.idx, D.yte.length - 1)];
        return `<div class="tiles"><div class="tile test"><span class="k">Test accuracy</span><span class="v">${(hist.teAcc.at(-1) * 100).toFixed(1)}%</span><span class="s">${D.Xte.length} unseen pictures</span></div><div class="tile"><span class="k">This picture is</span><span class="v" style="font-size:17px">${names[t]}</span><span class="s">${Lab.argmax(pr) === t ? 'the network agrees' : 'the network is wrong here'}</span></div></div>` +
          `<h3>What the network says${patch ? ' (with your patch)' : ''}</h3>` + Lab.probBars(pr, names);
      },
      info: (data, pp) => `<h3>How this heatmap was made</h3><p>${pp.method === 'grad' ? 'For each pixel: how much would the winning class score change if this pixel got a little brighter? The size of that slope (the gradient) is the heat.' : pp.method === 'gradcam' ? 'The last convolution layer has 10 maps of 8 × 8. Each map gets a weight: the average slope of the winning score with respect to it. The weighted sum, with negatives set to 0, is stretched to 16 × 16.' : `Each pixel shows how much the winning probability drops when a black ${pp.size} × ${pp.size} patch is centred there. This needs ${S * S} extra predictions.`}</p>`,
      charts: [{ title: 'Accuracy while training', series: [{ label: 'training', values: hist.trAcc, color: 'c0' }, { label: 'test', values: hist.teAcc, color: 'c1' }], xlabel: 'epoch', yMin: 0, yMax: 1 }],
      second: { title: 'The heatmap on its own', aspect: 1, draw(g, col, data, pp) { const x = current(pp), h = heat(pp, x), W = Math.min(g.w, g.h); Lab.drawMap(g.ctx, h.hm, S, S, (g.w - W) / 2, 0, W, W, { lo: 0, col }); } } };
  },
  statusText: (d) => `Trained on ${d.Xtr.length} pictures`
});
'''))

# ---------------------------------------------------------------- 4.10
PAGES.append(dict(
id='adversarial', num='4.10', level='Stretch', task='Fooling a network', name='Adversarial examples', short='Adversarial examples',
lead='Change every pixel by a tiny amount, in exactly the wrong direction, and a network that was 99% sure can confidently say something else. To a person the picture looks the same. This is why safety-critical vision systems need extra defences.',
how=[
 'Take a picture the network gets right, and compute the gradient: for each pixel, which way should it move to make the network more wrong?',
 'FGSM (fast gradient sign method): move every pixel by ±ε in that direction, all at once. ε is tiny, for example 0.05 on a 0–1 scale.',
 'Iterative attack: take many small steps instead of one big one, staying within ±ε of the original. It is stronger.',
 'Random noise of the same size, for comparison, almost never fools the network: the direction matters, not the amount.',
 'A targeted attack pushes towards a class you choose, instead of just away from the right one.'],
tries=[
 'Slide ε up slowly with FGSM. At what ε does the prediction flip? Can you see the change in the picture?',
 'Switch to random noise with the same ε. Why does it hardly ever work?',
 'Pick a target class, for example make a 1 look like an 8, using the iterative attack.',
 'Look at the success-rate chart: how much stronger is the iterative attack than FGSM at the same ε?'],
script=r'''
const S = 16;
const sets = { digits: { label: 'Digits 0–9', dim: 0, gen: (n, s, r) => Lab.makeImages('digits', n, S, 0.3 + s, r), thumb: Lab.imageThumb('digits') } };
let net = null, D = null, curve = null;
const names = ['0', '1', '2', '3', '4', '5', '6', '7', '8', '9'];
function attack(x, y, p, r) {
  const eps = p.eps, tgt = p.target === 'none' ? -1 : +p.target, d0 = x.d, d = Float32Array.from(d0), T = (v) => ({ c: 1, h: S, w: S, d: v });
  if (p.method === 'random') { for (let i = 0; i < d.length; i++) d[i] = Math.min(1, Math.max(0, d0[i] + (r() < 0.5 ? -eps : eps))); return T(d); }
  const steps = p.method === 'fgsm' ? 1 : 10, a = p.method === 'fgsm' ? eps : eps / 4;
  for (let s = 0; s < steps; s++) {
    const g = Lab.CNN.inputGrad(net, T(d), tgt >= 0 ? tgt : y, true).g, sgn = tgt >= 0 ? -1 : 1;
    for (let i = 0; i < d.length; i++) { const v = d[i] + sgn * a * Math.sign(g[i]); d[i] = Math.min(1, Math.max(0, Math.min(d0[i] + eps, Math.max(d0[i] - eps, v)))); }
  }
  return T(d);
}
Lab.unsup({ id: 'adversarial', sets, defaults: { dataset: 'digits', n: 600, noise: 0.3, test: 0.15 }, slow: true, slowText: 'Training the digit network, then attacking it…',
  dataFields: { n: 'Training images', nMin: 300, nMax: 1000, nStep: 100, noise: 'Distortion', noiseShort: 'Distortion' },
  mainKind: 'custom', mainAspect: 0.48, mainTitle: (d, p) => `Original, change (enlarged ×5) and attacked picture, ε = ${p.eps.toFixed(2)}`,
  legend: () => '<span class="sw"><span class="dot" style="background:var(--accent)"></span>pixel made brighter</span><span class="sw"><span class="dot" style="background:var(--c1)"></span>pixel made darker</span>',
  readout: () => 'ε is the largest change allowed for any pixel (pixels run from 0 to 1).',
  params: [
    { id: 'epochs', label: 'Epochs (train the victim network)', type: 'range', min: 2, max: 10, step: 1, value: 5 },
    { id: 'method', label: 'Attack', type: 'select', value: 'fgsm', live: true, options: [['fgsm', 'FGSM: one step of size ε'], ['iter', 'Iterative: 10 small steps'], ['random', 'Random noise of size ε (control)']] },
    { id: 'eps', label: 'ε (largest change per pixel)', type: 'range', min: 0, max: 0.4, step: 0.01, value: 0.1, live: true },
    { id: 'target', label: 'Push towards', type: 'select', value: 'none', live: true, options: [['none', 'Any wrong answer'], ...names.map((n) => [n, 'Digit ' + n])] },
    { id: 'idx', label: 'Test picture', type: 'range', min: 0, max: 39, step: 1, value: 0, live: true, show: (v) => v + 1 }
  ],
  drawMain(g, col, data, p) {
    if (!net) return; const i = Math.min(p.idx, D.Xte.length - 1), x = D.Xte[i], adv = attack(x, D.yte[i], p, Lab.rng(i)), diff = adv.d.map((v, j) => v - x.d[j]);
    const W = Math.min((g.w - 40) / 3, g.h - 40), ctx = g.ctx, pa = Lab.CNN.predict(net, x), pb = Lab.CNN.predict(net, adv);
    [[x.d, 'original', pa], [diff.map((v) => v * 5), 'change × 5', null], [adv.d, 'attacked', pb]].forEach(([arr, lbl, pr], k) => {
      const x0 = 10 + k * (W + 10);
      if (k === 1) Lab.drawMap(ctx, arr, S, S, x0, 4, W, W, { signed: true, lo: -1, hi: 1, col }); else Lab.drawMap(ctx, arr, S, S, x0, 4, W, W, { gray: true, lo: 0, hi: 1, col });
      ctx.fillStyle = col.ink; ctx.font = '13px "IBM Plex Sans", sans-serif'; ctx.textAlign = 'center';
      ctx.fillText(pr ? `${lbl}: "${names[Lab.argmax(pr)]}" ${Math.round(Math.max(...pr) * 100)}%` : lbl, x0 + W / 2, W + 24); ctx.textAlign = 'left';
    });
  },
  fit(X, p, ctx) {
    D = ctx.api.data;
    net = Lab.CNN.create([['conv', 6, 3], ['relu'], ['pool'], ['conv', 12, 3], ['relu'], ['pool'], ['dense', 10]], { c: 1, h: S, w: S }, ctx.rng);
    const hist = Lab.CNN.train(net, D.Xtr, D.ytr, { epochs: p.epochs, lr: 0.005, batch: 16, rng: ctx.rng, Xte: D.Xte, Yte: D.yte });
    const E = [0, 0.02, 0.05, 0.08, 0.12, 0.16, 0.2, 0.3], idx = D.Xte.map((x, i) => i).filter((i) => Lab.argmax(Lab.CNN.predict(net, D.Xte[i])) === D.yte[i]).slice(0, 40);
    curve = {}; ['fgsm', 'iter', 'random'].forEach((m) => { curve[m] = E.map((e) => [e, idx.filter((i) => Lab.argmax(Lab.CNN.predict(net, attack(D.Xte[i], D.yte[i], { eps: e, method: m, target: 'none' }, Lab.rng(i)))) !== D.yte[i]).length / Math.max(1, idx.length)]); });
    return {
      results(data, pp) {
        const i = Math.min(pp.idx, D.Xte.length - 1), x = D.Xte[i], adv = attack(x, D.yte[i], pp, Lab.rng(i)), pa = Lab.CNN.predict(net, x), pb = Lab.CNN.predict(net, adv), ka = Lab.argmax(pa), kb = Lab.argmax(pb);
        return `<div class="tiles"><div class="tile"><span class="k">Before</span><span class="v">"${names[ka]}" ${Math.round(pa[ka] * 100)}%</span><span class="s">true digit: ${names[D.yte[i]]}</span></div>` +
          `<div class="tile test"><span class="k">After the attack</span><span class="v">"${names[kb]}" ${Math.round(pb[kb] * 100)}%</span><span class="s">${kb !== ka ? 'fooled' : 'not fooled yet'}</span></div>` +
          `<div class="tile"><span class="k">Network accuracy</span><span class="v">${(hist.teAcc.at(-1) * 100).toFixed(0)}%</span><span class="s">on clean test pictures</span></div>` +
          `<div class="tile"><span class="k">Largest pixel change</span><span class="v">${pp.eps.toFixed(2)}</span><span class="s">${Math.round(pp.eps * 255)} out of 255 levels</span></div></div>` +
          `<h3>Probabilities after the attack</h3>` + Lab.probBars(pb, names, 4);
      },
      info: () => `<h3>The attack, in one line</h3><p class="mono">x' = x + ε · sign(∂loss/∂x)</p><p>Every pixel moves by exactly ε, up or down, whichever hurts the network most. The gradient is computed through the trained network, just like in training, but we change the picture instead of the weights.</p>`,
      second: { title: 'How often the attack succeeds (40 test pictures)', aspect: 0.48, draw(g, col, data, pp) {
        Lab.plotXY(g.ctx, { x: 0, y: 0, w: g.w, h: g.h }, { xr: [0, 0.3], yr: [0, 1], xlabel: 'ε', ylabel: 'fooled', yfmt: (v) => Math.round(v * 100) + '%', marker: Math.min(0.3, pp.eps), xticks: [0, 0.1, 0.2, 0.3], xfmt: (v) => v.toFixed(1),
          series: [{ label: 'FGSM', color: 'c0', dots: true, points: curve.fgsm }, { label: 'iterative', color: 'c2', dots: true, points: curve.iter }, { label: 'random noise', color: 'c1', dots: true, dash: [4, 3], points: curve.random }] }, col);
      } } };
  },
  statusText: (d) => `Trained on ${d.Xtr.length} digits, attacked 40 test pictures at 8 sizes of ε`
});
'''))
