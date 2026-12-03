PAGES = []

SENT_COMMON = r'''
const T = Lab.SentTask, TEST_GAP = 10;
const sets = { neg: { label: 'Reviews with "not"', dim: 0, gen: () => ({ X: [0, 0], y: [0, 0] }), thumb(c, col) { c.font = '14px "IBM Plex Mono", monospace'; [['the film', 0], ['was not', 1], ['really', 0], ['good', 2]].forEach(([w, k], i) => { c.fillStyle = k === 1 ? col.c1 : k === 2 ? col.accent : col.ink; c.fillText(w, 10, 30 + i * 28); }); } } };
function drawUnrolled(ctx, g, col, run, words, opt) {
  const n = words.length, cw = (g.w - 20) / Math.max(1, n), H = run.steps[0] ? run.steps[0].hn.length : 0, top = 34, rows = opt.rows || [['h', 'hn']];
  const cell = Math.max(3, Math.min(cw - 8, (g.h - top - 70) / (H * rows.length + (rows.length - 1) * 1.5)));
  ctx.font = '12px "IBM Plex Mono", monospace'; ctx.textAlign = 'center';
  words.forEach((w, t) => { const cx = 10 + (t + 0.5) * cw, s = run.steps[t];
    ctx.fillStyle = w === 'not' || w === 'never' ? col.c1 : T.pos.includes(w) || T.neg.includes(w) ? col.accent : col.ink;
    ctx.save(); ctx.translate(cx, top - 10); if (cw < 52) ctx.rotate(-0.5); ctx.fillText(w, 0, 0); ctx.restore();
    let y = top;
    rows.forEach(([lab, key, lo, hi], ri) => { const v = s[key]; for (let j = 0; j < H; j++) { const a = lo === 0 ? v[j] : (v[j] + 1) / 2, c = lo === 0 ? Lab.hexRgb(col.accent) : null;
        ctx.fillStyle = lo === 0 ? `rgba(${c.join(',')},${a.toFixed(3)})` : v[j] >= 0 ? `rgba(${Lab.hexRgb(col.accent).join(',')},${Math.min(1, Math.abs(v[j])).toFixed(3)})` : `rgba(${Lab.hexRgb(col.c1).join(',')},${Math.min(1, Math.abs(v[j])).toFixed(3)})`;
        ctx.fillRect(cx - cell / 2, y + j * cell, cell - 1, cell - 1); }
      if (t === 0) { ctx.save(); ctx.textAlign = 'right'; ctx.fillStyle = col.muted; ctx.font = '10.5px "IBM Plex Mono", monospace'; ctx.restore(); }
      y += H * cell + cell * 1.5; });
    if (t < n - 1) { ctx.strokeStyle = col.muted; ctx.lineWidth = 1.2; ctx.beginPath(); ctx.moveTo(cx + cell / 2 + 2, top + H * cell / 2); ctx.lineTo(cx + cw - cell / 2 - 2, top + H * cell / 2); ctx.stroke(); }
    const pp = run.probsAt[t][1], by = g.h - 44, bh = 30; ctx.fillStyle = col.grid; ctx.fillRect(cx - cw * 0.3, by, cw * 0.6, bh); ctx.fillStyle = pp > 0.5 ? col.good : col.bad; ctx.fillRect(cx - cw * 0.3, by + bh * (1 - pp), cw * 0.6, bh * pp);
    ctx.fillStyle = col.muted; ctx.font = '10.5px "IBM Plex Mono", monospace'; ctx.fillText(Math.round(pp * 100) + '%', cx, g.h - 4); ctx.font = '12px "IBM Plex Mono", monospace'; });
  ctx.textAlign = 'left'; ctx.fillStyle = col.muted; ctx.font = '11px "IBM Plex Sans", sans-serif'; ctx.fillText('P(positive) after each word ↓', 10, g.h - 50);
}
function sentence(p, Dte) { const c = T.parse(p.mine || ''); if (c.toks.length) return Object.assign(c, { custom: true }); const d = Dte[Math.min(p.idx, Dte.length - 1)]; return d; }
'''

# ---------------------------------------------------------------- 5.5
PAGES.append(dict(
id='rnn', num='5.5', level='Core', task='Reading in order', name='Recurrent neural networks (RNN)', short='Recurrent networks',
lead='Bag of words cannot tell "not good" from "good, not bad". A recurrent network reads one word at a time and carries a memory, the hidden state, from each word to the next. The catch: the memory fades, so a "not" far back is easily forgotten.',
how=[
 'Each word is turned into a small vector (an embedding) that is learned during training.',
 'At every step the network mixes the new word with its memory: h(t) = tanh(W · [word, h(t−1)] + b). The same W is used at every step.',
 'After the last word, a final layer reads the hidden state and says positive or negative.',
 'Training unrolls the network over the sentence and runs backpropagation through time: the error flows back through every step.',
 'The task: short reviews where "not" or "never" flips the meaning, with up to several filler words ("really very quite") between the "not" and the adjective.',
 'Test sentences have gaps up to 10 words, longer than in training, to see how far the memory reaches.'],
tries=[
 'Train with a longest gap of 0 and look at the accuracy-by-gap chart. Does it work beyond what it saw?',
 'Type your own sentence: "the plot was not really very good". Watch P(positive) change word by word.',
 'Set the shortest gap to 5 and the longest to 8, so every example is long-distance. Can the RNN learn at all? (This is the vanishing gradient.)',
 'Give it only 3 hidden units. Can it still do negation?'],
script=SENT_COMMON + r'''
let M = null, D = null;
Lab.unsup({ id: 'rnn', sets, defaults: { dataset: 'neg', n: 600, noise: 0, test: 0 }, slow: true, slowText: 'Training the RNN through time…',
  dataFields: { hide: ['noise', 'test'], n: 'Training sentences', nShort: 'Sentences', nMin: 200, nMax: 1500, nStep: 100 },
  mainKind: 'custom', mainAspect: 0.62, mainTitle: () => 'The RNN unrolled: one column per word, one square per hidden unit',
  legend: () => '<span class="sw"><span class="dot" style="background:var(--accent)"></span>unit positive</span><span class="sw"><span class="dot" style="background:var(--c1)"></span>unit negative</span>',
  readout: () => 'The arrow carries the hidden state to the next word.',
  params: [
    { id: 'H', label: 'Hidden units', type: 'range', min: 2, max: 24, step: 1, value: 12 },
    { id: 'mingap', label: 'Shortest gap in training sentences', type: 'range', min: 0, max: 8, step: 1, value: 0 },
    { id: 'gap', label: 'Longest gap in training sentences', type: 'range', min: 0, max: 8, step: 1, value: 3 },
    { id: 'epochs', label: 'Epochs', type: 'range', min: 2, max: 30, step: 1, value: 20 },
    { id: 'lr', label: 'Learning rate (Adam)', type: 'range', min: -3, max: -1.3, step: 0.1, value: -2, log: true },
    { id: 'idx', label: 'Test sentence', type: 'range', min: 0, max: 59, step: 1, value: 0, live: true, show: (v) => v + 1 },
    { id: 'mine', label: 'Or type a sentence (words from the list in How it works)', type: 'text', rows: 1, value: '', live: true }
  ],
  drawMain(g, col, data, p) { if (!M) return; const s = sentence(p, D.te), run = Lab.Seq.runClassifier(M, s.toks); drawUnrolled(g.ctx, g, col, run, s.words, {}); },
  fit(X, p, ctx) {
    const r = ctx.rng; D = { tr: T.set(r, ctx.n, p.gap, Math.min(p.mingap, p.gap)), te: T.set(Lab.rng(4242), 400, TEST_GAP) };
    M = Lab.Seq.classifier('rnn', T.words.length, 8, p.H, 2, r);
    const h = T.train(M, D.tr, { epochs: p.epochs, lr: p.lr, rng: r, batch: 8 }), bg = T.byGap(M, D.te, TEST_GAP), acc = T.acc(M, D.te);
    return { M,
      results(data, pp) { const s = sentence(pp, D.te), run = Lab.Seq.runClassifier(M, s.toks), pr = run.p[1];
        return `<div class="tiles"><div class="tile test"><span class="k">Test accuracy</span><span class="v">${(acc * 100).toFixed(1)}%</span><span class="s">400 sentences, gaps 0–${TEST_GAP}</span></div><div class="tile"><span class="k">Training accuracy</span><span class="v">${(h.acc.at(-1) * 100).toFixed(1)}%</span><span class="s">gaps ${Math.min(pp.mingap, pp.gap)}–${pp.gap}</span></div></div>` +
          `<h3>${s.custom ? 'Your sentence' : 'Test sentence ' + (pp.idx + 1)}</h3><p class="mono">${Lab.esc(s.words.join(' '))}</p><div class="tiles"><div class="tile"><span class="k">Network says</span><span class="v">${pr > 0.5 ? 'positive' : 'negative'}</span><span class="s">${Math.round(100 * Math.max(pr, 1 - pr))}% sure</span></div>${s.custom ? '' : `<div class="tile"><span class="k">Correct answer</span><span class="v">${s.y ? 'positive' : 'negative'}</span><span class="s">gap of ${s.gap} word${s.gap === 1 ? '' : 's'}</span></div>`}</div>`; },
      info: () => `<h3>Words it knows</h3><p class="mono" style="line-height:1.7">${T.words.slice(1).join(' · ')}</p><p>Any other word you type is skipped.</p>`,
      charts: [{ title: 'Training loss', series: [{ label: 'loss', values: h.loss, color: 'c0' }], xlabel: 'epoch', yMin: 0 }],
      second: { title: 'Test accuracy by gap between "not" and the adjective', aspect: 0.62, draw(g, col, data, pp) {
        Lab.plotXY(g.ctx, { x: 0, y: 0, w: g.w, h: g.h }, { xr: [0, TEST_GAP], yr: [0.3, 1], xlabel: 'gap (words)', ylabel: 'accuracy', yfmt: (v) => Math.round(v * 100) + '%', xticks: [0, 2, 4, 6, 8, 10], xfmt: (v) => v, marker: pp.gap,
          series: [{ label: 'RNN', points: bg.map((v, i) => [i, v]), color: 'accent', dots: true }, { label: 'guessing', points: [[0, 0.5], [TEST_GAP, 0.5]], color: 'muted', dash: [4, 4] }] }, col);
        g.ctx.fillStyle = col.muted; g.ctx.font = '11px "IBM Plex Sans", sans-serif'; g.ctx.fillText('← gaps seen in training', 46, g.h - 34);
      } } };
  },
  statusText: () => 'Trained the RNN, tested on 400 new sentences'
});
'''))

# ---------------------------------------------------------------- 5.6
PAGES.append(dict(
id='lstm-gru', num='5.6', level='Plus', task='Remembering longer', name='LSTM and GRU', short='LSTM and GRU',
lead='LSTM and GRU cells add gates: little valves, each between 0 and 1, that the network learns to open and close. A forget gate near 1 keeps a memory almost untouched for many steps, so "not" can survive a long run of filler words.',
how=[
 'LSTM keeps a separate cell state c, a conveyor belt that runs through time with only small, controlled changes.',
 'Forget gate f: how much of the old memory to keep. Input gate i: how much new information to write. Output gate o: how much of the memory to show.',
 'c(t) = f · c(t−1) + i · candidate. When f ≈ 1 and i ≈ 0, the memory passes through unchanged, and so does the gradient.',
 'GRU is a lighter version with two gates: update z (keep old vs take new) and reset r (how much of the past to use when making the new candidate).',
 'Here both a gated cell and a plain RNN train on the negation task from 5.5, but every training sentence has a long gap (5–8 filler words). With no short examples to start from, the plain RNN usually cannot learn at all.',
 'The gradient chart shows how strongly the error reaches each earlier word: in a plain RNN it shrinks step by step.'],
tries=[
 'Look at the forget gate on a long test sentence. Where does it stay open (bright), and where does it drop?',
 'Compare the LSTM and the RNN with the default long gaps. Then set the shortest gap to 0. Does the RNN catch up?',
 'Switch to GRU and show the update gate z. Is it similar to the LSTM forget gate?',
 'Look at the gradient chart: how many words back does the RNN signal fall to a tenth?'],
script=SENT_COMMON + r'''
let M = null, R = null, D = null, NORM = null;
const GATES = { lstm: [['f', 'forget gate f'], ['i', 'input gate i'], ['o', 'output gate o'], ['cn', 'cell state c']], gru: [['z', 'update gate z'], ['r', 'reset gate r'], ['hn', 'hidden state h']] };
function gradNorms(m, len) { const r = Lab.rng(7), out = new Array(len).fill(0); for (let k = 0; k < 40; k++) { const toks = []; for (let i = 0; i < len; i++) toks.push(T.id[T.fill[Math.floor(r() * T.fill.length)]]); const run = Lab.Seq.runClassifier(m, toks), b = Lab.Seq.backClassifier(m, run, k % 2); b.norms.forEach((v, i) => { out[i] += v / 40; }); }
  Lab.Seq.adam(m, 0, 1, { t: 0 }); return out; }
Lab.unsup({ id: 'lstm-gru', sets, defaults: { dataset: 'neg', n: 600, noise: 0, test: 0 }, slow: true, slowText: 'Training the gated network and a plain RNN…',
  dataFields: { hide: ['noise', 'test'], n: 'Training sentences', nShort: 'Sentences', nMin: 200, nMax: 1500, nStep: 100 },
  mainKind: 'custom', mainAspect: 0.62, mainTitle: (d, p) => `Inside the ${p.cell.toUpperCase()}: ${GATES[p.cell].find((x) => x[0] === p.gate) ? GATES[p.cell].find((x) => x[0] === p.gate)[1] : ''} for each word`,
  legend: (st, p) => '<span class="sw"><span class="dot" style="background:var(--accent)"></span>open (near 1)</span><span class="sw"><span class="dot" style="background:var(--grid)"></span>closed (near 0)</span>',
  readout: () => 'One square per unit. Bright = gate open.',
  params: [
    { id: 'cell', label: 'Cell', type: 'select', value: 'lstm', options: [['lstm', 'LSTM (forget, input, output gates)'], ['gru', 'GRU (update and reset gates)']], onChange(v, api) { api.setParam('gate', v === 'lstm' ? 'f' : 'z'); } },
    { id: 'H', label: 'Hidden units', type: 'range', min: 4, max: 16, step: 1, value: 8 },
    { id: 'mingap', label: 'Shortest gap in training sentences', type: 'range', min: 0, max: 10, step: 1, value: 5 },
    { id: 'gap', label: 'Longest gap in training sentences', type: 'range', min: 0, max: 10, step: 1, value: 8 },
    { id: 'epochs', label: 'Epochs', type: 'range', min: 2, max: 20, step: 1, value: 12 },
    { id: 'lr', label: 'Learning rate (Adam)', type: 'range', min: -3, max: -1.3, step: 0.1, value: -2, log: true },
    { id: 'gate', label: 'Show', type: 'select', value: 'f', live: true, options: [['f', 'LSTM forget gate f'], ['i', 'LSTM input gate i'], ['o', 'LSTM output gate o'], ['cn', 'LSTM cell state c'], ['z', 'GRU update gate z'], ['r', 'GRU reset gate r'], ['hn', 'hidden state h']] },
    { id: 'idx', label: 'Test sentence', type: 'range', min: 0, max: 59, step: 1, value: 0, live: true, show: (v) => v + 1 },
    { id: 'mine', label: 'Your sentence', type: 'text', rows: 1, value: '', live: true }
  ],
  drawMain(g, col, data, p) {
    if (!M) return; const s = sentence(p, D.te), run = Lab.Seq.runClassifier(M, s.toks), key = run.steps[0][p.gate] ? p.gate : 'hn', signed = key === 'cn' || key === 'hn';
    drawUnrolled(g.ctx, g, col, run, s.words, { rows: [['g', key, signed ? -1 : 0]] });
  },
  fit(X, p, ctx) {
    const r = ctx.rng; D = { tr: T.set(r, ctx.n, p.gap, Math.min(p.mingap, p.gap)), te: T.set(Lab.rng(4242), 400, TEST_GAP).sort((a, b) => b.gap - a.gap) };
    M = Lab.Seq.classifier(p.cell, T.words.length, 8, p.H, 2, Lab.rng(ctx.seed + 3)); R = Lab.Seq.classifier('rnn', T.words.length, 8, p.H, 2, Lab.rng(ctx.seed + 3));
    const o = { epochs: p.epochs, lr: p.lr, rng: Lab.rng(ctx.seed + 4), batch: 8 }, hM = T.train(M, D.tr, o), hR = T.train(R, D.tr, Object.assign({}, o, { rng: Lab.rng(ctx.seed + 4) }));
    const bM = T.byGap(M, D.te, TEST_GAP), bR = T.byGap(R, D.te, TEST_GAP), aM = T.acc(M, D.te), aR = T.acc(R, D.te), nM = gradNorms(M, 14), nR = gradNorms(R, 14);
    const name = p.cell.toUpperCase();
    return {
      results(data, pp) { const s = sentence(pp, D.te), pr = Lab.Seq.runClassifier(M, s.toks).p[1], prR = Lab.Seq.runClassifier(R, s.toks).p[1];
        return `<div class="tiles"><div class="tile test"><span class="k">${name}, test</span><span class="v">${(aM * 100).toFixed(1)}%</span><span class="s">gaps 0–${TEST_GAP}</span></div><div class="tile"><span class="k">Plain RNN, test</span><span class="v">${(aR * 100).toFixed(1)}%</span><span class="s">same data and size</span></div></div>` +
          `<h3>${s.custom ? 'Your sentence' : 'Test sentence ' + (pp.idx + 1) + ` (gap ${s.gap})`}</h3><p class="mono">${Lab.esc(s.words.join(' '))}</p>` +
          `<div class="tiles"><div class="tile"><span class="k">${name} says</span><span class="v">${pr > 0.5 ? 'positive' : 'negative'}</span><span class="s">${Math.round(100 * Math.max(pr, 1 - pr))}% sure</span></div><div class="tile"><span class="k">RNN says</span><span class="v">${prR > 0.5 ? 'positive' : 'negative'}</span><span class="s">${s.custom ? '' : 'correct: ' + (s.y ? 'positive' : 'negative')}</span></div></div>`; },
      info: (data, pp) => pp.cell === 'lstm' ? `<h3>LSTM step</h3><p class="mono" style="line-height:1.7">f = σ(W_f [x, h] + b_f)<br>i = σ(W_i [x, h] + b_i)<br>o = σ(W_o [x, h] + b_o)<br>c = f · c + i · tanh(W_g [x, h] + b_g)<br>h = o · tanh(c)</p>` : `<h3>GRU step</h3><p class="mono" style="line-height:1.7">z = σ(W_z [x, h] + b_z)<br>r = σ(W_r [x, h] + b_r)<br>n = tanh(W_n [x, r · h] + b_n)<br>h = (1 − z) · n + z · h</p>`,
      charts: [{ title: 'Test accuracy by gap', series: [{ label: name, values: bM, color: 'c0' }, { label: 'RNN', values: bR, color: 'c1' }], xs: bM.map((_, i) => i), xlabel: 'gap', yMin: 0.3, yMax: 1, note: `<span class="cls" style="background:var(--c0)"></span>${name} <span class="cls" style="background:var(--c1)"></span>plain RNN` },
               { title: 'Training loss', series: [{ label: name, values: hM.loss, color: 'c0' }, { label: 'RNN', values: hR.loss, color: 'c1' }], xlabel: 'epoch', yMin: 0 }],
      second: { title: 'How strongly the error reaches each earlier word', aspect: 0.62, draw(g, col) {
        const L = nM.length, lg = (v) => Math.log10(Math.max(v, 1e-6)), all = nM.concat(nR).map(lg), lo = Math.floor(Math.min(...all)), hi = Math.ceil(Math.max(...all));
        Lab.plotXY(g.ctx, { x: 0, y: 0, w: g.w, h: g.h }, { xr: [0, L - 1], yr: [lo, hi], xlabel: 'steps back from the last word', ylabel: 'gradient size (log)', yfmt: (v) => '1e' + Math.round(v), xticks: [0, 3, 6, 9, 12], xfmt: (v) => v,
          series: [{ label: name, points: nM.map((v, i) => [L - 1 - i, lg(v)]), color: 'c0', dots: true }, { label: 'RNN', points: nR.map((v, i) => [L - 1 - i, lg(v)]), color: 'c1', dots: true }] }, col);
      } } };
  },
  statusText: () => 'Trained both networks, tested on 400 new sentences'
});
'''))

# ---------------------------------------------------------------- 5.7
PAGES.append(dict(
id='seq2seq', num='5.7', level='Plus', task='Sequence in, sequence out', name='Sequence-to-sequence (encoder–decoder)', short='Encoder–decoder',
lead='Translation, summarising and answering all turn one sequence into another of a different length. An encoder reads the whole input into one vector, and a decoder writes the output from that vector, one token at a time. Everything must squeeze through that one vector, and long inputs do not fit.',
how=[
 'The encoder is a GRU that reads the input letters one by one. Its final hidden state is the context vector.',
 'The decoder is a second GRU that starts from the context vector and a start token, and predicts the first output letter.',
 'Each predicted letter is fed back in to predict the next one, until it predicts the end token.',
 'In training the decoder is fed the correct previous letter (teacher forcing), and the loss is summed over every output position.',
 'The tasks are simple on purpose: reverse, copy or sort a few letters. The difficulty is the length: everything must fit through the context vector.',
 'Attention (Module 6) removes this bottleneck by letting the decoder look back at every encoder step.'],
tries=[
 'Train on reversing up to 5 letters. On the accuracy-by-length chart, what happens beyond 5?',
 'Make the context vector smaller (fewer hidden units). Which lengths suffer first?',
 'Type your own letters (a–h) and compare the output with the right answer.',
 'Which is easier, copy or reverse? Why might reverse be easier for this network?'],
script=r'''
const AL = 'abcdefgh', TOK = (ch) => AL.indexOf(ch) + 2, CH = (t) => AL[t - 2] || '?';
const TASKS = { reverse: { label: 'Reverse the letters', f: (s) => s.slice().reverse() }, copy: { label: 'Copy the letters', f: (s) => s.slice() }, sort: { label: 'Sort the letters', f: (s) => s.slice().sort((a, b) => a - b) } };
const sets = {}; Object.keys(TASKS).forEach((k) => { sets[k] = { label: TASKS[k].label, dim: 0, gen: () => ({ X: [0, 0], y: [0, 0] }), thumb(c, col) { c.font = '16px "IBM Plex Mono", monospace'; const s = [2, 5, 3, 7]; c.fillStyle = col.ink; c.fillText(s.map(CH).join(' '), 12, 52); c.fillStyle = col.accent; c.fillText('↓', 60, 82); c.fillText(TASKS[k].f(s).map(CH).join(' '), 12, 112); } }; });
let M = null, TEST = null, F = null;
const rnd = (r, len) => Array.from({ length: len }, () => 2 + Math.floor(r() * AL.length));
function current(p) { const mine = String(p.mine || '').toLowerCase().split('').filter((c) => AL.includes(c)).map(TOK); if (mine.length) return { src: mine, custom: true }; return TEST[Math.min(p.idx, TEST.length - 1)]; }
Lab.unsup({ id: 'seq2seq', sets, defaults: { dataset: 'reverse' }, slow: true, slowText: 'Training the encoder and decoder…',
  dataFields: { hide: ['n', 'noise', 'test'] },
  mainKind: 'custom', mainAspect: 0.75, mainTitle: () => 'Encoder → context vector → decoder',
  legend: () => '<span class="sw"><span class="dot" style="background:var(--good)"></span>right letter</span><span class="sw"><span class="dot" style="background:var(--bad)"></span>wrong letter</span>',
  readout: () => 'Every bit of the input has to pass through the context vector in the middle.',
  params: [
    { id: 'H', label: 'Context vector size (hidden units)', type: 'range', min: 4, max: 40, step: 2, value: 24 },
    { id: 'maxLen', label: 'Longest training input', type: 'range', min: 3, max: 8, step: 1, value: 5 },
    { id: 'steps', label: 'Training steps (sequences)', type: 'range', min: 1000, max: 16000, step: 500, value: 8000 },
    { id: 'lr', label: 'Learning rate (Adam)', type: 'range', min: -3, max: -1.5, step: 0.1, value: -2, log: true },
    { id: 'idx', label: 'Test example', type: 'range', min: 0, max: 47, step: 1, value: 0, live: true, show: (v) => v + 1 },
    { id: 'mine', label: 'Or type letters a–h', type: 'text', rows: 1, value: '', live: true }
  ],
  drawMain(g, col, data, p) {
    if (!M) return; const ex = current(p), tgt = F(ex.src), dec = Lab.Seq.decode(M, ex.src, ex.src.length + 3), ctx = g.ctx, H = dec.context.length;
    const cs = Math.min(30, (g.w - 24) / 12), lab = (t, y) => { ctx.font = '12px "IBM Plex Sans", sans-serif'; ctx.fillStyle = col.muted; ctx.textAlign = 'left'; ctx.fillText(t, 12, y); };
    const chip = (t, x, y, ok) => { ctx.fillStyle = ok === undefined ? Lab.kcol(t, 0.25) : ok ? Lab.kcol(3, 0.35) : col.bad; ctx.fillRect(x, y, cs - 2, cs - 2); ctx.fillStyle = ok === false ? '#fff' : col.ink; ctx.font = `600 ${Math.round(cs * 0.5)}px "IBM Plex Mono", monospace`; ctx.textAlign = 'center'; ctx.fillText(CH(t), x + cs / 2 - 1, y + cs * 0.68); ctx.textAlign = 'left'; };
    const u = (g.h - 10) / 4;
    lab('input (the encoder reads it →)', 14); ex.src.forEach((t, i) => chip(t, 12 + i * cs, 20));
    const cw = Math.min(22, (g.w - 24) / H); lab(`context vector: ${H} numbers`, u + 14);
    for (let j = 0; j < H; j++) { const v = dec.context[j]; ctx.fillStyle = `rgba(${Lab.hexRgb(v >= 0 ? col.accent : col.c1).join(',')},${Math.min(1, Math.abs(v)).toFixed(3)})`; ctx.fillRect(12 + j * cw, u + 20, cw - 2, cs - 4); }
    lab('output (the decoder writes it →)', 2 * u + 14); dec.out.forEach((t, i) => chip(t, 12 + i * cs, 2 * u + 20, t === tgt[i]));
    lab('right answer', 3 * u + 14); tgt.forEach((t, i) => chip(t, 12 + i * cs, 3 * u + 20));
  },
  fit(X, p, ctx) {
    F = TASKS[ctx.key].f; const r = ctx.rng; M = Lab.Seq.seq2seq('gru', AL.length + 2, 10, p.H, r);
    const st = {}, losses = []; let acc = 0;
    for (let s = 0; s < p.steps; s++) { const src = rnd(r, 2 + Math.floor(r() * (p.maxLen - 1))); acc += Lab.Seq.lossS2S(M, src, F(src), true); if ((s + 1) % 8 === 0) Lab.Seq.adam(M, p.lr, 8, st, 5); if ((s + 1) % 250 === 0) { losses.push(acc / 250); acc = 0; } }
    const tr = Lab.rng(31); TEST = []; for (let L = 2; L <= 11; L++) for (let k = 0; k < (L <= 9 ? 6 : 3); k++) TEST.push({ src: rnd(tr, L) });
    TEST = TEST.filter((_, i) => i < 48); TEST.sort(() => 0);
    const byLen = [], tg = Lab.rng(77);
    for (let L = 2; L <= 11; L++) { let ex = 0, ch = 0, n = 0, nc = 0; for (let k = 0; k < 40; k++) { const src = rnd(tg, L), t = F(src), o = Lab.Seq.decode(M, src, L + 3).out; if (o.length === t.length && o.every((v, i) => v === t[i])) ex++; t.forEach((v, i) => { if (o[i] === v) ch++; nc++; }); n++; } byLen.push([L, ex / n, ch / nc]); }
    return {
      results(data, pp) { const ex = current(pp), t = F(ex.src), o = Lab.Seq.decode(M, ex.src, ex.src.length + 3).out, inTr = byLen.filter((b) => b[0] <= pp.maxLen), outTr = byLen.filter((b) => b[0] > pp.maxLen);
        const avg = (a, k) => a.length ? a.reduce((s, b) => s + b[k], 0) / a.length : NaN;
        return `<div class="tiles"><div class="tile test"><span class="k">Exact, trained lengths</span><span class="v">${(avg(inTr, 1) * 100).toFixed(0)}%</span><span class="s">2–${pp.maxLen} letters, all right</span></div><div class="tile"><span class="k">Exact, longer inputs</span><span class="v">${outTr.length ? (avg(outTr, 1) * 100).toFixed(0) + '%' : '–'}</span><span class="s">${pp.maxLen + 1}–11 letters</span></div></div>` +
          `<h3>${ex.custom ? 'Your input' : 'Test example ' + (pp.idx + 1)}</h3><p class="mono">${ex.src.map(CH).join('')} → ${o.map(CH).join('') || '(nothing)'} <span style="color:var(--muted)">(right: ${t.map(CH).join('')})</span></p>`; },
      info: () => `<h3>Sizes</h3><p>Letters a–h plus start and end tokens: 10 symbols. Each symbol has a 10-number embedding. Encoder and decoder are GRUs with ${p.H} hidden units; the decoder ends in a layer that picks one of the 10 symbols.</p>`,
      charts: [{ title: 'Training loss', series: [{ label: 'loss', values: losses, color: 'c0' }], xs: losses.map((_, i) => (i + 1) * 250), xlabel: 'steps', yMin: 0 }],
      second: { title: 'Accuracy by input length (40 random inputs each)', aspect: 0.75, draw(g, col, data, pp) {
        Lab.plotXY(g.ctx, { x: 0, y: 0, w: g.w, h: g.h }, { xr: [2, 11], yr: [0, 1], xlabel: 'letters in the input', yfmt: (v) => Math.round(v * 100) + '%', xticks: [2, 3, 4, 5, 6, 7, 8, 9, 10, 11], xfmt: (v) => v, marker: pp.maxLen,
          series: [{ label: 'whole output right', points: byLen.map((b) => [b[0], b[1]]), color: 'accent', dots: true }, { label: 'letters right', points: byLen.map((b) => [b[0], b[2]]), color: 'c1', dots: true, dash: [4, 3] }] }, col);
      } } };
  },
  statusText: (d, m) => 'Trained on random letter strings'
});
'''))

# ---------------------------------------------------------------- 5.8
PAGES.append(dict(
id='hmm', num='5.8', level='Plus', task='Hidden causes', name='Hidden Markov models', short='Hidden Markov models',
lead='Sometimes the thing you care about is hidden and you only see its effects: the weather from whether people carry umbrellas, or a cheating dealer from the dice. A hidden Markov model describes how the hidden state changes and what each state tends to produce, then works backwards from what you saw.',
how=[
 'Hidden states (rain or dry) follow each other with transition probabilities, for example "the weather stays the same 70% of the time".',
 'Each state produces observations with emission probabilities, for example "people carry umbrellas on 90% of rainy days".',
 'Forward–backward: for every day, combine all the evidence before it and after it to get P(rain on that day).',
 'Viterbi: find the single most likely sequence of hidden states, with dynamic programming over the trellis.',
 'The sequence shown was generated from the true model. The sliders change what the decoder assumes, so you can see what happens when your model is wrong.',
 'Click an observation to change it and watch the evidence spread to its neighbours.'],
tries=[
 'Set "stays the same" to 0.5. Viterbi now just follows each day\'s observation. Why?',
 'Raise it to 0.95. Which single odd days does Viterbi now ignore?',
 'Click one day in the middle of a rainy run to "no umbrella". Does the decoder believe it?',
 'Switch to the casino. How many rolls does it take before the decoder suspects the loaded die?'],
script=r'''
const SETS = { umbrella: { label: 'Umbrella and weather', states: ['dry', 'rain'], obs: ['–', '☂'], obsName: ['no umbrella', 'umbrella'], stay: 0.7, emit: 0.9, T: 18 },
  casino: { label: 'Casino with a loaded die', states: ['fair', 'loaded'], obs: ['1', '2', '3', '4', '5', '6'], obsName: ['1', '2', '3', '4', '5', '6'], stay: 0.92, emit: 0.5, T: 36 } };
const sets = {}; Object.keys(SETS).forEach((k) => { sets[k] = { label: SETS[k].label, dim: 0, gen: () => ({ X: [0, 0], y: [0, 0] }), thumb(c, col) { c.font = '20px "IBM Plex Mono", monospace'; c.fillStyle = col.ink; c.fillText(SETS[k].obs.slice(0, 2).concat(SETS[k].obs.slice(0, 2)).join(' '), 14, 60); c.fillStyle = col.accent; for (let i = 0; i < 4; i++) { c.beginPath(); c.arc(24 + i * 32, 100, 8, 0, 7); c.fill(); } } }; });
function model(S, stay, emit) {
  const A = [[stay, 1 - stay], [1 - stay, stay]];
  const B = S.obs.length === 2 ? [[emit, 1 - emit], [1 - emit, emit]] : [[1 / 6, 1 / 6, 1 / 6, 1 / 6, 1 / 6, 1 / 6], [0, 1, 2, 3, 4].map(() => (1 - emit) / 5).concat([emit])];
  return { A, B, pi: [0.5, 0.5] };
}
function sample(S, m, T, r) { const h = [], o = []; let s = r() < 0.5 ? 0 : 1; for (let t = 0; t < T; t++) { if (t) s = r() < m.A[s][0] ? 0 : 1; h.push(s); let u = r(), k = 0; while (k < m.B[s].length - 1 && (u -= m.B[s][k]) > 0) k++; o.push(k); } return { h, o }; }
function fb(m, o) {
  const T = o.length, al = [], be = new Array(T), sc = [];
  for (let t = 0; t < T; t++) { const a = [0, 1].map((j) => (t ? al[t - 1][0] * m.A[0][j] + al[t - 1][1] * m.A[1][j] : m.pi[j]) * m.B[j][o[t]]), s = a[0] + a[1] || 1e-300; sc.push(s); al.push(a.map((v) => v / s)); }
  be[T - 1] = [1, 1]; for (let t = T - 2; t >= 0; t--) { const b = [0, 1].map((i) => [0, 1].reduce((a, j) => a + m.A[i][j] * m.B[j][o[t + 1]] * be[t + 1][j], 0)), s = b[0] + b[1] || 1e-300; be[t] = b.map((v) => v / s); }
  const post = al.map((a, t) => { const g = [a[0] * be[t][0], a[1] * be[t][1]], s = g[0] + g[1]; return g.map((v) => v / s); });
  return { post, ll: sc.reduce((a, s) => a + Math.log(s), 0) };
}
function viterbi(m, o) {
  const T = o.length, lg = (x) => Math.log(Math.max(x, 1e-300)); let d = [0, 1].map((j) => lg(m.pi[j]) + lg(m.B[j][o[0]])); const bp = [];
  for (let t = 1; t < T; t++) { const nd = [], b = []; for (let j = 0; j < 2; j++) { const c = [0, 1].map((i) => d[i] + lg(m.A[i][j])), k = c[0] >= c[1] ? 0 : 1; nd.push(c[k] + lg(m.B[j][o[t]])); b.push(k); } d = nd; bp.push(b); }
  const path = [d[0] >= d[1] ? 0 : 1]; for (let t = T - 2; t >= 0; t--) path.unshift(bp[t][path[0]]); return path;
}
let SEQ = null, S = null, lay = null;
Lab.unsup({ id: 'hmm', sets, defaults: { dataset: 'umbrella' }, auto: true,
  dataFields: { hide: ['n', 'noise', 'test'] },
  mainKind: 'custom', mainAspect: 0.5, mainTitle: () => 'The trellis: what you saw (top), what the model works out (circles), the truth (bottom)',
  legend: () => '<span class="sw"><span class="dot" style="background:var(--accent)"></span>Viterbi path</span><span class="sw"><span class="dot" style="background:var(--c1)"></span>circle size = P(state)</span>',
  readout: () => 'Click an observation in the top row to change it.',
  params: [
    { id: 'stay', label: 'Assumed P(state stays the same)', type: 'range', min: 0.5, max: 0.99, step: 0.01, value: 0.7, live: true },
    { id: 'emit', label: 'Assumed strength of the evidence', type: 'range', min: 0.5, max: 0.99, step: 0.01, value: 0.9, live: true, hint: 'Umbrella: P(umbrella | rain). Casino: P(6 | loaded die).' },
    { id: 'T', label: 'Length of the sequence', type: 'range', min: 8, max: 40, step: 1, value: 18 },
    { id: 'reroll', label: 'Generate another sequence', type: 'range', min: 1, max: 20, step: 1, value: 1 }
  ],
  drawMain(g, col, data, p) {
    if (!SEQ) return; const m = model(S, p.stay, p.emit), o = SEQ.o, T = o.length, F = fb(m, o), V = viterbi(m, o), ctx = g.ctx;
    const L = 64, cw = (g.w - L - 10) / T, rowY = [g.h * 0.36, g.h * 0.64], R = Math.min(cw * 0.45, g.h * 0.12); lay = { L, cw, top: 6, h: 30 };
    ctx.font = `${Math.min(20, cw * 0.85)}px "IBM Plex Mono", monospace`; ctx.textAlign = 'center';
    o.forEach((k, t) => { const x = L + (t + 0.5) * cw; ctx.fillStyle = col.grid; ctx.fillRect(x - cw / 2 + 1, 6, cw - 2, 30); ctx.fillStyle = col.ink; ctx.fillText(S.obs[k], x, 27); });
    ctx.strokeStyle = col.accent; ctx.lineWidth = 3; ctx.beginPath(); V.forEach((s, t) => { const x = L + (t + 0.5) * cw; t ? ctx.lineTo(x, rowY[s]) : ctx.moveTo(x, rowY[s]); }); ctx.stroke();
    F.post.forEach((pp, t) => [0, 1].forEach((s) => { const x = L + (t + 0.5) * cw; ctx.fillStyle = Lab.kcol(1, 0.85); ctx.beginPath(); ctx.arc(x, rowY[s], Math.max(1.5, R * Math.sqrt(pp[s])), 0, 7); ctx.fill(); if (V[t] === s) { ctx.strokeStyle = col.accent; ctx.lineWidth = 2; ctx.beginPath(); ctx.arc(x, rowY[s], R + 2, 0, 7); ctx.stroke(); } }));
    SEQ.h.forEach((s, t) => { const x = L + (t + 0.5) * cw; ctx.fillStyle = s === V[t] ? col.good : col.bad; ctx.fillRect(x - cw / 2 + 2, g.h - 26, cw - 4, 18); ctx.fillStyle = '#fff'; ctx.font = `${Math.min(11, cw * 0.4)}px "IBM Plex Mono", monospace`; ctx.fillText(S.states[s].slice(0, cw > 34 ? 6 : 1), x, g.h - 13); });
    ctx.textAlign = 'left'; ctx.fillStyle = col.muted; ctx.font = '12px "IBM Plex Sans", sans-serif';
    ctx.fillText('seen', 4, 26); ctx.fillText(S.states[0], 4, rowY[0] + 4); ctx.fillText(S.states[1], 4, rowY[1] + 4); ctx.fillText('truth', 4, g.h - 13);
  },
  pointer(type, e) { if (type !== 'pointerdown' || e.view !== 'main' || !lay || e.y > lay.top + lay.h + 4) return; const t = Math.floor((e.x - lay.L) / lay.cw); if (t < 0 || t >= SEQ.o.length) return; SEQ.o[t] = (SEQ.o[t] + 1) % S.obs.length; return 'results'; },
  fit(X, p, ctx) {
    S = SETS[ctx.key]; const truth = model(S, S.stay, S.emit); SEQ = sample(S, truth, p.T, Lab.rng(ctx.seed * 31 + p.reroll));
    return {
      results(data, pp) { const m = model(S, pp.stay, pp.emit), F = fb(m, SEQ.o), V = viterbi(m, SEQ.o), T = SEQ.o.length, vOk = V.filter((s, t) => s === SEQ.h[t]).length, pOk = F.post.filter((q, t) => (q[1] > q[0] ? 1 : 0) === SEQ.h[t]).length, oOk = SEQ.o.filter((k, t) => (S.obs.length === 2 ? k : k === 5 ? 1 : 0) === SEQ.h[t]).length;
        return `<div class="tiles"><div class="tile test"><span class="k">Viterbi path right</span><span class="v">${vOk} / ${T}</span><span class="s">days that match the truth</span></div><div class="tile"><span class="k">Forward–backward right</span><span class="v">${pOk} / ${T}</span><span class="s">pick the likelier state each day</span></div>` +
          `<div class="tile"><span class="k">Just trusting each observation</span><span class="v">${oOk} / ${T}</span><span class="s">${S.obs.length === 2 ? 'umbrella means rain' : 'a 6 means loaded'}</span></div><div class="tile"><span class="k">log P(observations)</span><span class="v">${F.ll.toFixed(1)}</span><span class="s">higher = assumed model fits better</span></div></div>` +
          `<p class="status">True model: stays the same ${S.stay}, evidence strength ${S.emit}. You assume ${pp.stay.toFixed(2)} and ${pp.emit.toFixed(2)}.</p>`; },
      info: (data, pp) => { const m = model(S, pp.stay, pp.emit); return `<h3>Assumed model</h3><p class="mono" style="line-height:1.7">P(${S.states[0]} → ${S.states[0]}) = ${m.A[0][0].toFixed(2)}<br>P(${S.states[1]} → ${S.states[1]}) = ${m.A[1][1].toFixed(2)}<br>${S.obs.length === 2 ? `P(umbrella | rain) = ${m.B[1][1].toFixed(2)}<br>P(no umbrella | dry) = ${m.B[0][0].toFixed(2)}` : `fair die: every face 1/6<br>loaded die: P(6) = ${m.B[1][5].toFixed(2)}, others ${(m.B[1][0]).toFixed(2)}`}</p><p><b>Viterbi in one line:</b></p><p class="mono">best(t, j) = max over i of best(t−1, i) · P(i → j) · P(obs | j)</p>`; },
      second: { title: `P(${S.states[1]}) on each step, from forward–backward`, aspect: 0.5, draw(g, col, data, pp) {
        const m = model(S, pp.stay, pp.emit), F = fb(m, SEQ.o), T = SEQ.o.length;
        Lab.plotXY(g.ctx, { x: 0, y: 0, w: g.w, h: g.h }, { xr: [1, T], yr: [0, 1], xlabel: 'step', ylabel: `P(${S.states[1]})`, yfmt: (v) => v.toFixed(2), xfmt: (v) => Math.round(v),
          series: [{ label: 'truth', points: SEQ.h.flatMap((s, t) => [[t + 0.5, s], [t + 1.5, s]]), color: 'muted', dash: [3, 3] }, { label: 'forward–backward', points: F.post.map((q, t) => [t + 1, q[1]]), color: 'c1', dots: true }] }, col);
      } } };
  },
  statusText: () => 'Decoded the sequence'
});
'''))
