PAGES = []

# ---------------------------------------------------------------- 4.1
PAGES.append(dict(
id='image-grid', num='4.1', level='Core', task='Pictures as numbers', name='An image is a grid of numbers', short='Image as numbers',
lead='A computer never sees a picture. It sees a grid of pixels, and every pixel is a few numbers: how much red, green and blue light to mix, each from 0 to 255.',
how=[
 'The picture is cut into a grid of small squares called pixels. More pixels per side means more detail and more numbers.',
 'Each colour pixel stores three numbers: red, green and blue (RGB), each from 0 (none) to 255 (full). A grey picture needs only one number per pixel.',
 'So a 16 × 16 colour picture is 16 × 16 × 3 = 768 numbers. That list of numbers is all a neural network ever receives.',
 'The three channels can be seen as three separate grey pictures stacked on top of each other.'],
tries=[
 'Hover over the sun in the painted scene. Which channel is largest? Now hover over the sky.',
 'Switch to 8 × 8. Can you still tell what the picture shows? How many numbers does it take now?',
 'Choose "Red only": bright cells have lots of red. Where is the house roof bright, and why is the grass dark?',
 'Pick the blank picture and draw a digit with the white brush. Turn on the numbers and read your digit as a grid.'],
script=r'''
const PIC = { scene: 'Painted scene', smiley: 'Smiley', digit: 'Digit 7', rainbow: 'Colour gradient', blank: 'Blank canvas' };
const sets = {};
Object.keys(PIC).forEach((k) => { sets[k] = { label: PIC[k], dim: 0, gen: () => ({ X: [0, 0], y: [0, 0] }), thumb(c) { Lab.drawRGB(c, Lab.makePicture(k, 32), 0, 0, 144, 144); } }; });
let work = null, workKey = '', hov = null;
const CH = { r: 0, g: 1, b: 2 };
function img(p, key) { const k = key + '|' + p.res; if (workKey !== k) { workKey = k; work = Lab.makePicture(key, +p.res); } return work; }
function px(t, i) { const n = t.w * t.h; return [t.d[i], t.d[n + i], t.d[2 * n + i]].map((v) => Math.round(v * 255)); }
function layout(g, t) { const cell = Math.floor(Math.min(g.w, g.h) / t.w); return { cell, x0: Math.floor((g.w - cell * t.w) / 2), y0: Math.floor((g.h - cell * t.h) / 2) }; }
let lastG = null, key0 = 'scene', A = null;
Lab.unsup({ id: 'image-grid', statusText: () => 'Picture ready', sets, defaults: { dataset: 'scene' }, auto: true,
  dataFields: { hide: ['n', 'noise', 'test'], noReseed: true },
  mainKind: 'custom', mainAspect: 1,
  mainTitle: (d, p) => `The picture as ${p.res} × ${p.res} pixels`,
  legend: () => '<span class="sw">Hover a pixel to read its numbers · drag to paint with the brush</span>',
  readout: () => hov ? `Row ${hov.y + 1}, column ${hov.x + 1}:  R = ${hov.v[0]}  G = ${hov.v[1]}  B = ${hov.v[2]}` : 'Hover a pixel to read its numbers.',
  params: [
    { id: 'res', label: 'Resolution (pixels per side)', type: 'select', value: '16', live: true, options: [['8', '8 × 8'], ['16', '16 × 16'], ['32', '32 × 32'], ['64', '64 × 64']] },
    { id: 'chan', label: 'Show', type: 'select', value: 'rgb', live: true, options: [['rgb', 'Full colour (R, G and B mixed)'], ['r', 'Red channel only'], ['g', 'Green channel only'], ['b', 'Blue channel only'], ['gray', 'Grey (one number per pixel)']] },
    { id: 'nums', label: 'Write the numbers in the cells', type: 'check', value: true, live: true },
    { id: 'brush', label: 'Brush colour', type: 'select', value: '255,255,255', live: true, options: [['255,255,255', 'White'], ['0,0,0', 'Black'], ['224,60,49', 'Red'], ['47,111,214', 'Blue'], ['60,154,60', 'Green'], ['255,211,77', 'Yellow']] }
  ],
  drawMain(g, col, data, p, model) {
    key0 = A.st.dataset;
    const t = img(p, key0), lay = layout(g, t), n = t.w * t.h; lastG = { g, lay, t };
    const vals = [], show = p.chan;
    for (let i = 0; i < n; i++) { const v = px(t, i); vals.push(show === 'gray' ? Math.round(0.299 * v[0] + 0.587 * v[1] + 0.114 * v[2]) : show === 'rgb' ? v : v[CH[show]]); }
    const ctx = g.ctx, c = lay.cell;
    for (let y = 0; y < t.h; y++) for (let x = 0; x < t.w; x++) {
      const v = vals[y * t.w + x]; let fill;
      if (show === 'rgb') fill = `rgb(${v.join(',')})`;
      else if (show === 'gray') fill = `rgb(${v},${v},${v})`;
      else { const a = [0, 0, 0]; a[CH[show]] = v; fill = `rgb(${a.join(',')})`; }
      ctx.fillStyle = fill; ctx.fillRect(lay.x0 + x * c, lay.y0 + y * c, c, c);
    }
    if (c >= 6) { ctx.strokeStyle = 'rgba(128,128,128,.35)'; ctx.lineWidth = 1; ctx.beginPath(); for (let i = 0; i <= t.w; i++) { ctx.moveTo(lay.x0 + i * c + 0.5, lay.y0); ctx.lineTo(lay.x0 + i * c + 0.5, lay.y0 + t.h * c); ctx.moveTo(lay.x0, lay.y0 + i * c + 0.5); ctx.lineTo(lay.x0 + t.w * c, lay.y0 + i * c + 0.5); } ctx.stroke(); }
    if (p.nums && c >= 20) {
      ctx.textAlign = 'center'; ctx.textBaseline = 'middle';
      for (let y = 0; y < t.h; y++) for (let x = 0; x < t.w; x++) {
        const v = vals[y * t.w + x], cx = lay.x0 + (x + 0.5) * c, cy = lay.y0 + (y + 0.5) * c;
        const lum = show === 'rgb' ? 0.299 * v[0] + 0.587 * v[1] + 0.114 * v[2] : show === 'gray' ? v : v * 0.6;
        ctx.fillStyle = lum > 140 ? '#000' : '#fff';
        if (show === 'rgb') { if (c >= 40) { ctx.font = `${Math.min(11, c / 4)}px "IBM Plex Mono", monospace`; v.forEach((u, j) => ctx.fillText(u, cx, cy + (j - 1) * c * 0.26)); } }
        else { ctx.font = `${Math.min(13, c / 2.6)}px "IBM Plex Mono", monospace`; ctx.fillText(v, cx, cy); }
      }
    }
    if (hov && hov.x < t.w && hov.y < t.h) { ctx.strokeStyle = col.accent; ctx.lineWidth = 3; ctx.strokeRect(lay.x0 + hov.x * c, lay.y0 + hov.y * c, c, c); }
  },
  pointer(type, e, api) {
    if (e.view !== 'main' || !lastG) return;
    const { lay, t } = lastG, x = Math.floor((e.x - lay.x0) / lay.cell), y = Math.floor((e.y - lay.y0) / lay.cell);
    if (type === 'pointerleave') { hov = null; return 'redraw'; }
    if (x < 0 || y < 0 || x >= t.w || y >= t.h) return;
    const n = t.w * t.h, i = y * t.w + x;
    if (e.down && type !== 'pointerup') {
      const b = api.p.brush.split(',').map((v) => +v / 255), rr = t.w >= 32 ? 1 : 0;
      for (let dy = -rr; dy <= rr; dy++) for (let dx = -rr; dx <= rr; dx++) { const xx = x + dx, yy = y + dy; if (xx < 0 || yy < 0 || xx >= t.w || yy >= t.h) continue; const j = yy * t.w + xx; for (let ch = 0; ch < 3; ch++) t.d[ch * n + j] = b[ch]; }
    }
    hov = { x, y, v: px(t, i) };
    return 'results';
  },
  trainWord: 'Reset the picture',
  fit(X, p, ctx) { A = ctx.api; workKey = ''; hov = null; return { results(data, pp) {
    const r = +pp.res, n = r * r, ch = pp.chan === 'gray' ? 1 : 3;
    let h = `<div class="tiles"><div class="tile"><span class="k">Pixels</span><span class="v">${r} × ${r}</span><span class="s">${n} little squares</span></div>`;
    h += `<div class="tile test"><span class="k">Numbers stored</span><span class="v">${n * ch}</span><span class="s">${r} × ${r} × ${ch} channel${ch > 1 ? 's' : ''}</span></div>`;
    h += `<div class="tile"><span class="k">Each number</span><span class="v">0–255</span><span class="s">one byte: 256 possible levels</span></div>`;
    h += `<div class="tile"><span class="k">Hovered pixel</span><span class="v" style="font-size:15px">${hov ? hov.v.join(', ') : '–'}</span><span class="s">${hov ? 'red, green, blue' : 'move over the picture'}</span></div></div>`;
    h += `<p class="status">A network's input layer gets exactly these ${n * ch} numbers, usually divided by 255 so they sit between 0 and 1.</p>`;
    return h;
  }, info(data, pp) {
    const t = work; if (!t) return '';
    const row = hov ? hov.y : Math.floor(t.h / 2), vals = [];
    for (let x = 0; x < Math.min(t.w, 16); x++) { const v = px(t, row * t.w + x); vals.push(pp.chan === 'gray' ? Math.round(0.299 * v[0] + 0.587 * v[1] + 0.114 * v[2]) : pp.chan === 'rgb' ? '(' + v.join(',') + ')' : v[CH[pp.chan]]); }
    return `<h3>Row ${row + 1} as numbers</h3><p class="mono" style="word-break:break-all">${vals.join(' ')}${t.w > 16 ? ' …' : ''}</p><p>Stack every row one after another and the whole picture becomes one long list (a vector) of ${t.w * t.h * (pp.chan === 'gray' ? 1 : 3)} numbers.</p>`;
  }, second: { title: 'The three channels, as three grey pictures', aspect: 0.42, draw(g, col) {
    const t = work; if (!t) return; const n = t.w * t.h, s = Math.min((g.w - 40) / 3, g.h - 26);
    ['Red', 'Green', 'Blue'].forEach((nm, c) => { const x0 = 10 + c * (s + 10); Lab.drawMap(g.ctx, t.d, t.w, t.h, x0, 4, s, s, { gray: true, lo: 0, hi: 1, off: c * n, col }); g.ctx.fillStyle = col.ink; g.ctx.font = '12px "IBM Plex Sans", sans-serif'; g.ctx.textAlign = 'center'; g.ctx.fillText(nm, x0 + s / 2, s + 20); });
  } } }; }
});
'''))

# ---------------------------------------------------------------- 4.2
PAGES.append(dict(
id='convolution', num='4.2', level='Core', task='Finding patterns', name='Convolution and filters', short='Convolution',
lead='A filter is a tiny grid of weights, usually 3 × 3, that slides over the picture. At every spot it multiplies the pixels under it by its weights and adds them up. Different weights find different patterns: edges, blur, sharp details.',
how=[
 'Put the 3 × 3 kernel on top of the picture, centred on one pixel.',
 'Multiply each of the 9 pixels by the kernel weight on top of it, and add the 9 products. That sum is one pixel of the output.',
 'Slide one step and repeat, until every position has an output value. The result is called a feature map.',
 'Weights that add up to 1 keep the brightness (blur, sharpen). Weights that add up to 0 react only where the picture changes (edges).',
 'A CNN does not get its kernels from a person: it learns the weights during training.'],
tries=[
 'Pick "Vertical edges" on the shapes picture. Which sides of the square light up? Now "Horizontal edges".',
 'Hover a pixel: the Model tab shows the 9 multiplications that made its output value.',
 'Type your own kernel: all 0 except −1 on the left and +1 on the right. Which preset is it close to?',
 'Turn on "keep only positive values" (ReLU). Half of the edges disappear. Why?'],
script=r'''
const KER = { identity: [0,0,0, 0,1,0, 0,0,0], blur: [1,1,1, 1,1,1, 1,1,1].map((v) => +(v / 9).toFixed(3)), gauss: [1,2,1, 2,4,2, 1,2,1].map((v) => v / 16),
  sharpen: [0,-1,0, -1,5,-1, 0,-1,0], vedge: [-1,0,1, -2,0,2, -1,0,1], hedge: [-1,-2,-1, 0,0,0, 1,2,1], outline: [-1,-1,-1, -1,8,-1, -1,-1,-1], emboss: [-2,-1,0, -1,1,1, 0,1,2] };
const PIC = { shapes: 'Shapes', scene: 'Painted scene', digit: 'Digit 7', checker: 'Checkerboard', smiley: 'Smiley' };
const sets = {};
Object.keys(PIC).forEach((k) => { sets[k] = { label: PIC[k], dim: 0, gen: () => ({ X: [0, 0], y: [0, 0] }), thumb(c) { Lab.drawRGB(c, Lab.makePicture(k, 32), 0, 0, 144, 144); } }; });
let pos = null, cache = {}, lay = {};
function input(key, res) { const k = key + res; if (!cache[k]) cache[k] = Lab.toGray(Lab.makePicture(key, res)); return cache[k]; }
function output(g, p) { const o = Lab.conv2d(g, p.k, 3); if (p.relu) for (let i = 0; i < o.d.length; i++) o.d[i] = Math.max(0, o.d[i]); return o; }
function box(g, n) { const cell = Math.floor(Math.min(g.w, g.h) / n); return { cell, x0: Math.floor((g.w - cell * n) / 2), y0: Math.floor((g.h - cell * n) / 2) }; }
let A = null;
Lab.unsup({ id: 'convolution', statusText: () => 'Filter applied to every pixel', sets, defaults: { dataset: 'shapes' }, auto: true,
  dataFields: { hide: ['n', 'noise', 'test'], noReseed: true },
  mainKind: 'custom', mainAspect: 1, mainTitle: () => 'Input (hover to move the filter)',
  legend: () => '<span class="sw"><span class="dot" style="background:var(--accent)"></span>positive output</span><span class="sw"><span class="dot" style="background:var(--c1)"></span>negative output</span>',
  readout: () => pos ? `Filter centred on row ${pos.y + 1}, column ${pos.x + 1}` : 'Hover either picture to place the filter.',
  params: [
    { id: 'preset', label: 'Kernel', type: 'select', value: 'vedge', live: true, options: [['identity', 'Identity (no change)'], ['blur', 'Box blur'], ['gauss', 'Gaussian blur'], ['sharpen', 'Sharpen'], ['vedge', 'Vertical edges (Sobel)'], ['hedge', 'Horizontal edges (Sobel)'], ['outline', 'Outline (all edges)'], ['emboss', 'Emboss'], ['custom', 'My own (edit the grid)']],
      onChange(v, api) { if (KER[v]) api.setParam('k', KER[v]); } },
    { id: 'k', label: 'The 9 weights (type to edit)', type: 'grid', size: 3, value: KER.vedge, live: true, onChange(v, api) { const m = Object.keys(KER).find((n) => KER[n].every((u, i) => Math.abs(u - v[i]) < 1e-3)); api.setParam('preset', m || 'custom'); } },
    { id: 'relu', label: 'Keep only positive values (ReLU)', type: 'check', value: false, live: true },
    { id: 'res', label: 'Picture size', type: 'select', value: '32', live: true, options: [['16', '16 × 16'], ['32', '32 × 32'], ['48', '48 × 48']] }
  ],
  drawMain(g, col, data, p) {
    const inp = input(A.st.dataset, +p.res), b = box(g, inp.w); lay.main = b;
    Lab.drawMap(g.ctx, inp.d, inp.w, inp.h, b.x0, b.y0, b.cell * inp.w, b.cell * inp.h, { gray: true, lo: 0, hi: 1, col });
    if (pos) { g.ctx.strokeStyle = col.accent; g.ctx.lineWidth = 3; g.ctx.strokeRect(b.x0 + (pos.x - 1) * b.cell, b.y0 + (pos.y - 1) * b.cell, 3 * b.cell, 3 * b.cell); }
  },
  pointer(type, e) {
    const b = lay[e.view]; if (!b) return;
    if (type === 'pointerleave') return;
    const n = +A.p.res, x = Math.floor((e.x - b.x0) / b.cell), y = Math.floor((e.y - b.y0) / b.cell);
    if (x < 0 || y < 0 || x >= n || y >= n) return;
    if (pos && pos.x === x && pos.y === y) return;
    pos = { x, y }; return 'results';
  },
  trainWord: 'Apply the filter',
  fit(X, p0, ctx) { A = ctx.api; return {
    results(data, p) {
      const inp = input(A.st.dataset, +p.res), o = output(inp, p), sum = p.k.reduce((a, b) => a + b, 0);
      let lo = Infinity, hi = -Infinity; o.d.forEach((v) => { lo = Math.min(lo, v); hi = Math.max(hi, v); });
      const here = pos ? o.d[pos.y * o.w + pos.x] : null;
      return `<div class="tiles"><div class="tile"><span class="k">Output size</span><span class="v">${o.w} × ${o.h}</span><span class="s">same as the input: zero padding at the borders</span></div>` +
        `<div class="tile test"><span class="k">Weights add up to</span><span class="v">${Lab.fmt(sum, 2)}</span><span class="s">${Math.abs(sum) < 1e-6 ? 'reacts only to changes: an edge finder' : Math.abs(sum - 1) < 1e-3 ? 'keeps overall brightness' : 'changes overall brightness'}</span></div>` +
        `<div class="tile"><span class="k">Output range</span><span class="v" style="font-size:16px">${Lab.fmt(lo, 2)} … ${Lab.fmt(hi, 2)}</span><span class="s">input pixels are 0 (black) to 1 (white)</span></div>` +
        `<div class="tile"><span class="k">At the filter</span><span class="v">${here === null ? '–' : Lab.fmt(here, 2)}</span><span class="s">${pos ? 'see the Model tab for the sum' : 'hover the picture'}</span></div></div>` +
        `<p class="status">Each output pixel = sum of (pixel × weight) over the 3 × 3 window. A CNN learns these 9 weights by itself.</p>`;
    },
    info(data, p) {
      if (!pos) return '<h3>The sum at one pixel</h3><p>Hover the picture to see the 9 multiplications.</p>';
      const inp = input(A.st.dataset, +p.res); let rows = '', tot = 0;
      for (let dy = -1; dy <= 1; dy++) { rows += '<tr>'; for (let dx = -1; dx <= 1; dx++) { const yy = pos.y + dy, xx = pos.x + dx, v = yy >= 0 && xx >= 0 && yy < inp.h && xx < inp.w ? inp.d[yy * inp.w + xx] : 0, w = p.k[(dy + 1) * 3 + dx + 1]; tot += v * w; rows += `<td>${Lab.fmt(v, 2)}<br><span style="color:var(--muted)">× ${Lab.fmt(w, 2)}</span></td>`; } rows += '</tr>'; }
      return `<h3>The sum at row ${pos.y + 1}, column ${pos.x + 1}</h3><table class="cm">${rows}</table><p>Pixel × weight, added up: <b class="mono">${Lab.fmt(tot, 3)}</b>${p.relu ? ` → after ReLU <b class="mono">${Lab.fmt(Math.max(0, tot), 3)}</b>` : ''}.</p>`;
    },
    second: { title: 'Output: the feature map', aspect: 1, draw(g, col, data, p) {
      const inp = input(A.st.dataset, +p.res), o = output(inp, p), b = box(g, o.w); lay.second = b;
      const signed = !p.relu && p.k.some((v) => v < 0);
      Lab.drawMap(g.ctx, o.d, o.w, o.h, b.x0, b.y0, b.cell * o.w, b.cell * o.h, signed ? { signed: true, col } : { gray: true, col });
      if (pos) { g.ctx.strokeStyle = col.accent; g.ctx.lineWidth = 3; g.ctx.strokeRect(b.x0 + pos.x * b.cell, b.y0 + pos.y * b.cell, b.cell, b.cell); }
    } }
  }; }
});
'''))

# ---------------------------------------------------------------- 4.3
PAGES.append(dict(
id='pooling', num='4.3', level='Core', task='Shrinking maps', name='Pooling and stride', short='Pooling and stride',
lead='Feature maps are big. Pooling shrinks them: look at a small window, keep one number (the largest, or the average), then jump ahead by the stride. The strong signals survive and the map gets much smaller.',
how=[
 'Place a window (for example 2 × 2) on the top-left corner of the feature map.',
 'Max pooling keeps the largest number in the window. Average pooling keeps the mean.',
 'Move the window by the stride (for example 2 cells) and repeat, row by row.',
 'Output size per side = ⌊(input − window) ÷ stride⌋ + 1. A 2 × 2 window with stride 2 halves each side, so it keeps 1 number in 4.',
 'Because only the strongest value counts, a pattern that moves by one pixel usually gives the same result: the network becomes less fussy about exact positions.'],
tries=[
 'Drag the step slider and watch which value wins in each window.',
 'Window 2, stride 1: the windows overlap. How much smaller is the output now?',
 'Window 3, stride 3 on the 12 × 12 map: what is the output size? Check it with the formula.',
 'Switch max to average on the edge map. Which one keeps thin edges brighter?'],
script=r'''
function mk(key, r) {
  if (key === 'numbers') { const n = 8, d = []; for (let i = 0; i < n * n; i++) d.push(Math.floor(r() * 10)); return { n, d }; }
  const n = 12, src = key === 'edges' ? Lab.toGray(Lab.makePicture('shapes', 12)) : Lab.toGray(Lab.makePicture('smiley', 12));
  const e = key === 'edges' ? Lab.conv2d(src, [-1, 0, 1, -2, 0, 2, -1, 0, 1], 3) : src;
  const m = Math.max(...e.d.map(Math.abs)) || 1; return { n, d: Array.from(e.d, (v) => Math.round(Math.abs(v) / m * 9)) };
}
const sets = {
  numbers: { label: 'Random numbers 8 × 8', dim: 0, gen: () => ({ X: [0, 0], y: [0, 0] }), thumb(c, col) { const t = mk('numbers', Lab.rng(3)); Lab.drawCells(c, t.d, 8, 8, 0, 0, 18, col, { lo: 0, hi: 9 }); } },
  edges: { label: 'Edge map 12 × 12', dim: 0, gen: () => ({ X: [0, 0], y: [0, 0] }), thumb(c, col) { const t = mk('edges'); Lab.drawCells(c, t.d, 12, 12, 0, 0, 12, col, { lo: 0, hi: 9, grid: false }); } },
  smiley: { label: 'Smiley 12 × 12', dim: 0, gen: () => ({ X: [0, 0], y: [0, 0] }), thumb(c, col) { const t = mk('smiley'); Lab.drawCells(c, t.d, 12, 12, 0, 0, 12, col, { lo: 0, hi: 9, grid: false }); } }
};
let map = null, lay = {}, L = null;
function pool(p) {
  const n = map.n, k = +p.win, s = +p.stride, on = Math.floor((n - k) / s) + 1, out = [], win = [];
  for (let y = 0; y < on; y++) for (let x = 0; x < on; x++) {
    let best = -1, bi = 0, sum = 0;
    for (let dy = 0; dy < k; dy++) for (let dx = 0; dx < k; dx++) { const i = (y * s + dy) * n + x * s + dx, v = map.d[i]; sum += v; if (v > best) { best = v; bi = i; } }
    out.push(p.op === 'max' ? best : +(sum / (k * k)).toFixed(1)); win.push({ x: x * s, y: y * s, bi });
  }
  return { on, out, win };
}
function cur(p, P) { return Math.min(P.out.length - 1, Math.round(p.step / 100 * (P.out.length - 1))); }
L = Lab.unsup({ id: 'pooling', statusText: () => 'Map pooled', sets, defaults: { dataset: 'numbers' }, auto: true,
  dataFields: { hide: ['n', 'noise', 'test'] },
  mainKind: 'custom', mainAspect: 1, mainTitle: (d, p) => 'Input feature map',
  legend: () => '<span class="sw"><span class="ring" style="border-color:var(--accent)"></span>current window</span><span class="sw"><span class="ring" style="border-color:var(--c1)"></span>the value that wins</span>',
  readout: () => 'Drag the step slider, or hover the output, to move the window.',
  params: [
    { id: 'op', label: 'Pooling', type: 'select', value: 'max', live: true, options: [['max', 'Max: keep the largest'], ['avg', 'Average: keep the mean']] },
    { id: 'win', label: 'Window size', type: 'select', value: '2', live: true, options: [['2', '2 × 2'], ['3', '3 × 3']] },
    { id: 'stride', label: 'Stride (how far the window jumps)', type: 'select', value: '2', live: true, options: [['1', '1 cell'], ['2', '2 cells'], ['3', '3 cells']] },
    { id: 'step', label: 'Step through the windows', type: 'range', min: 0, max: 100, step: 1, value: 0, live: true, show: (v) => v === 0 ? 'start' : v === 100 ? 'end' : v + '%' }
  ],
  drawMain(g, col, data, p) {
    if (!map) return; const P = pool(p), i = cur(p, P), w = P.win[i], n = map.n, cell = Math.floor(Math.min(g.w, g.h) / n), x0 = (g.w - cell * n) / 2, y0 = (g.h - cell * n) / 2;
    Lab.drawCells(g.ctx, map.d, n, n, x0, y0, cell, col, { lo: 0, hi: 9, numbers: true });
    const ctx = g.ctx, k = +p.win; ctx.strokeStyle = col.accent; ctx.lineWidth = 3.5; ctx.strokeRect(x0 + w.x * cell, y0 + w.y * cell, k * cell, k * cell);
    if (p.op === 'max') { const bx = w.bi % n, by = Math.floor(w.bi / n); ctx.strokeStyle = col.c1; ctx.lineWidth = 3; ctx.beginPath(); ctx.arc(x0 + (bx + 0.5) * cell, y0 + (by + 0.5) * cell, cell * 0.38, 0, 7); ctx.stroke(); }
  },
  pointer(type, e, api) {
    if (e.view !== 'second' || type === 'pointerleave' || !lay.second) return;
    const b = lay.second, x = Math.floor((e.x - b.x0) / b.cell), y = Math.floor((e.y - b.y0) / b.cell);
    if (x < 0 || y < 0 || x >= b.on || y >= b.on) return;
    const idx = y * b.on + x, pct = b.on * b.on > 1 ? Math.round(idx / (b.on * b.on - 1) * 100) : 0;
    if (pct === api.p.step) return; api.setParam('step', pct); return 'results';
  },
  trainWord: 'New numbers',
  fit(X, p, ctx) { map = mk(ctx.key, Lab.rng(ctx.seed)); return {
    results(data, pp) {
      const P = pool(pp), n = map.n, k = +pp.win, s = +pp.stride;
      return `<div class="tiles"><div class="tile"><span class="k">Input</span><span class="v">${n} × ${n}</span><span class="s">${n * n} numbers</span></div>` +
        `<div class="tile test"><span class="k">Output</span><span class="v">${P.on} × ${P.on}</span><span class="s">${P.on * P.on} numbers</span></div>` +
        `<div class="tile"><span class="k">Kept</span><span class="v">${Math.round(100 * P.on * P.on / (n * n))}%</span><span class="s">of the numbers survive</span></div>` +
        `<div class="tile"><span class="k">Windows overlap?</span><span class="v">${s < k ? 'yes' : 'no'}</span><span class="s">${s < k ? 'stride is smaller than the window' : s > k ? 'some cells are skipped' : 'they tile the map exactly'}</span></div></div>` +
        `<p class="status">Output side = ⌊(${n} − ${k}) ÷ ${s}⌋ + 1 = ${P.on}.</p>`;
    },
    info(data, pp) {
      const P = pool(pp), i = cur(pp, P), w = P.win[i], k = +pp.win, vals = [];
      for (let dy = 0; dy < k; dy++) for (let dx = 0; dx < k; dx++) vals.push(map.d[(w.y + dy) * map.n + w.x + dx]);
      return `<h3>Window ${i + 1} of ${P.out.length}</h3><p class="mono">[ ${vals.join(', ')} ] → ${pp.op === 'max' ? 'largest' : 'mean'} = <b>${P.out[i]}</b></p><p>It starts at row ${w.y + 1}, column ${w.x + 1} of the input and becomes cell ${i + 1} of the output.</p>`;
    },
    second: { title: 'Pooled output (hover a cell)', aspect: 1, draw(g, col, data, pp) {
      const P = pool(pp), i = cur(pp, P), cell = Math.floor(Math.min(g.w, g.h) / Math.max(P.on, 4)), x0 = (g.w - cell * P.on) / 2, y0 = (g.h - cell * P.on) / 2;
      lay.second = { x0, y0, cell, on: P.on };
      Lab.drawCells(g.ctx, P.out, P.on, P.on, x0, y0, cell, col, { lo: 0, hi: 9, numbers: true, fmt: (v) => String(v) });
      g.ctx.strokeStyle = col.accent; g.ctx.lineWidth = 3.5; g.ctx.strokeRect(x0 + (i % P.on) * cell, y0 + Math.floor(i / P.on) * cell, cell, cell);
    } }
  }; }
});
'''))
