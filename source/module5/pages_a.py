PAGES = []

# ---------------------------------------------------------------- 5.1
PAGES.append(dict(
id='bag-of-words', num='5.1', level='Core', task='Text as numbers', name='Bag of words and TF-IDF', short='Bag of words and TF-IDF',
lead='A model cannot read words, so the simplest trick is to count them. Every document becomes a row of numbers, one column per word in the vocabulary. TF-IDF then turns the volume down on words that appear everywhere, so the words that make a document special stand out.',
how=[
 'Split each document into words and (optionally) drop very common "stop words" such as the, and, a.',
 'The vocabulary is every distinct word left. Each document becomes a vector with one number per vocabulary word.',
 'Counts: how many times the word appears. Binary: 1 if it appears at all.',
 'TF-IDF: count × idf, where idf = log((1 + N) / (1 + documents containing the word)) + 1. A word in every document gets the smallest idf.',
 'Two documents are compared with cosine similarity: 1 means the same mix of words, 0 means no words in common.',
 'Word order is thrown away completely: "dog bites man" and "man bites dog" get the same vector.'],
tries=[
 'Switch between counts and TF-IDF. Which columns fade, and why?',
 'Untick "remove stop words" with counts. Which pairs of documents suddenly look similar?',
 'Edit the text: add a document that mixes two topics. Which documents is it closest to?',
 'Write "dog bites man" and "man bites dog" as two documents. What is their similarity?'],
script=r'''
const PRESETS = {
  topics: { label: 'Sport, tech, cooking', text: 'the team won the football match in the final minute\nthe striker scored two goals and the team celebrated\nthe new phone has a faster chip and a bigger screen\nthe laptop chip is faster and the battery lasts longer\nthe soup needs fresh garlic onion and a little salt\nbake the bread with flour water salt and fresh yeast' },
  reviews: { label: 'Film and hotel reviews', text: 'great film with brilliant acting and a clever plot\nthe acting was brilliant and the music was great\nboring film with a weak plot and terrible acting\nterrible music and a boring weak ending\nthe hotel room was clean and the staff were friendly\ndirty room and rude staff at the hotel' },
  order: { label: 'Word order test', text: 'dog bites man\nman bites dog\nthe man walks the dog\nthe dog walks the man' } };
const STOP = new Set(['the', 'a', 'an', 'and', 'with', 'in', 'was', 'were', 'is', 'at', 'of', 'to', 'has', 'it', 'on', 'for', 'two', 'little']);
const sets = {}; Object.keys(PRESETS).forEach((k) => { sets[k] = { label: PRESETS[k].label, dim: 0, gen: () => ({ X: [0, 0], y: [0, 0] }), thumb(c, col) { c.fillStyle = col.ink; c.font = '15px "IBM Plex Mono", monospace'; PRESETS[k].text.split('\n').slice(0, 5).forEach((l, i) => c.fillText(l.slice(0, 13), 8, 26 + i * 26)); } }; });
let lastKey = null, M = null;
const cos = (a, b) => { let d = 0, x = 0, y = 0; for (let i = 0; i < a.length; i++) { d += a[i] * b[i]; x += a[i] * a[i]; y += b[i] * b[i]; } return x && y ? d / Math.sqrt(x * y) : 0; };
function analyse(text, p) {
  const docs = text.split('\n').map((l) => l.trim()).filter(Boolean).slice(0, 8).map((l) => l.toLowerCase().split(/[^a-z0-9']+/).filter((w) => w && !(p.stop && STOP.has(w))));
  const df = {}; docs.forEach((d) => new Set(d).forEach((w) => { df[w] = (df[w] || 0) + 1; }));
  const vocab = Object.keys(df).sort((a, b) => df[b] - df[a] || a.localeCompare(b)), N = docs.length;
  const idf = vocab.map((w) => Math.log((1 + N) / (1 + df[w])) + 1);
  const V = docs.map((d) => vocab.map((w, j) => { const c = d.filter((x) => x === w).length; return p.weight === 'binary' ? (c ? 1 : 0) : p.weight === 'tfidf' ? c * idf[j] : c; }));
  const S = V.map((a) => V.map((b) => cos(a, b)));
  return { docs, vocab, idf, V, S, df, N };
}
Lab.unsup({ id: 'bag-of-words', sets, defaults: { dataset: 'topics' }, auto: true,
  dataFields: { hide: ['n', 'noise', 'test'], noReseed: true },
  mainKind: 'custom', mainAspect: 0.62, mainTitle: (d, p) => `Document × word table (${p.weight === 'tfidf' ? 'TF-IDF' : p.weight})`,
  legend: () => '<span class="sw"><span class="dot" style="background:var(--accent)"></span>bigger number</span><span class="sw"><span class="dot" style="background:var(--c1)"></span>selected document</span>',
  readout: () => 'Columns are the most heavily weighted words; the full vocabulary is in the Model tab.',
  params: [
    { id: 'text', label: 'Documents (one per line)', type: 'text', rows: 7, value: PRESETS.topics.text },
    { id: 'weight', label: 'Weighting', type: 'select', value: 'tfidf', options: [['count', 'Counts'], ['binary', 'Binary (present or not)'], ['tfidf', 'TF-IDF']] },
    { id: 'stop', label: 'Remove stop words (the, and, a …)', type: 'check', value: true },
    { id: 'doc', label: 'Selected document', type: 'range', min: 1, max: 8, step: 1, value: 1, live: true, show: (v) => 'D' + v }
  ],
  drawMain(g, col, data, p) {
    if (!M) return; const ctx = g.ctx, N = M.N, sel = Math.min(p.doc, N) - 1;
    const tot = M.vocab.map((w, j) => [j, M.V.reduce((a, r) => a + r[j], 0)]).sort((a, b) => b[1] - a[1]);
    const L = 36, top = 78, cell = Math.max(14, Math.min(40, Math.floor((g.w - L - 6) / Math.min(tot.length, 16)), Math.floor((g.h - top - 6) / N)));
    const K = Math.min(tot.length, Math.floor((g.w - L - 6) / cell)), cols = tot.slice(0, K).map((t) => t[0]).sort((a, b) => a - b);
    const hi = Math.max(1e-9, ...M.V.flat());
    ctx.font = '11px "IBM Plex Mono", monospace';
    cols.forEach((j, k) => { ctx.save(); ctx.translate(L + k * cell + cell / 2 + 3, top - 6); ctx.rotate(-1.0); ctx.fillStyle = col.ink; ctx.fillText(M.vocab[j], 0, 0); ctx.restore(); });
    M.V.forEach((row, i) => {
      ctx.fillStyle = i === sel ? col.c1 : col.muted; ctx.fillText('D' + (i + 1), 4, top + i * cell + cell / 2 + 4);
      cols.forEach((j, k) => { const v = row[j], t = v / hi, x = L + k * cell, y = top + i * cell;
        ctx.fillStyle = Lab.kcol(0, 0.08 + 0.85 * t); ctx.fillStyle = `rgba(${Lab.hexRgb(col.accent).join(',')},${(v ? 0.12 + 0.8 * t : 0).toFixed(3)})`; ctx.fillRect(x, y, cell - 1, cell - 1);
        if (v && cell >= 20) { ctx.fillStyle = t > 0.6 ? '#fff' : col.ink; ctx.textAlign = 'center'; ctx.fillText(p.weight === 'tfidf' ? v.toFixed(1) : String(v), x + cell / 2, y + cell / 2 + 4); ctx.textAlign = 'left'; } });
      if (i === sel) { ctx.strokeStyle = col.c1; ctx.lineWidth = 2; ctx.strokeRect(L - 1, top + i * cell - 1, cols.length * cell + 1, cell + 1); }
    });
  },
  fit(X, p, ctx) {
    if (ctx.key !== lastKey) { if (lastKey !== null) { ctx.api.setParam('text', PRESETS[ctx.key].text); p.text = PRESETS[ctx.key].text; } lastKey = ctx.key; }
    M = analyse(p.text, p);
    return { ...M,
      results(data, pp) {
        const i = Math.min(pp.doc, M.N) - 1, sims = M.S[i].map((v, j) => [j, v]).filter((s) => s[0] !== i).sort((a, b) => b[1] - a[1]), topw = M.vocab.map((w, j) => [w, M.V[i][j]]).filter((t) => t[1]).sort((a, b) => b[1] - a[1]).slice(0, 6);
        return `<div class="tiles"><div class="tile"><span class="k">Documents</span><span class="v">${M.N}</span><span class="s">one row each</span></div><div class="tile"><span class="k">Vocabulary</span><span class="v">${M.vocab.length}</span><span class="s">numbers per document</span></div>` +
          `<div class="tile test"><span class="k">Closest to D${i + 1}</span><span class="v">${sims.length ? 'D' + (sims[0][0] + 1) : '–'}</span><span class="s">cosine ${sims.length ? sims[0][1].toFixed(2) : ''}</span></div><div class="tile"><span class="k">Zeros in the table</span><span class="v">${Math.round(100 * M.V.flat().filter((v) => !v).length / Math.max(1, M.V.flat().length))}%</span><span class="s">text vectors are sparse</span></div></div>` +
          `<h3>D${i + 1}: its biggest words</h3><div class="probs">${topw.map(([w, v]) => `<div class="pr"><span>${Lab.esc(w)}</span><span class="tr"><span style="width:${(100 * v / topw[0][1]).toFixed(0)}%"></span></span><span class="n">${pp.weight === 'tfidf' ? v.toFixed(2) : v}</span></div>`).join('')}</div>`;
      },
      info: () => `<h3>Vocabulary and idf</h3><p class="mono" style="line-height:1.7">${M.vocab.map((w, j) => `${Lab.esc(w)}<sub>${M.idf[j].toFixed(2)}</sub>`).join(' · ')}</p><p>The small number is the idf. Words found in more documents get a smaller idf, so TF-IDF weighs them down.</p>`,
      second: { title: 'Cosine similarity between documents', aspect: 0.62, draw(g, col, data, pp) {
        const N = M.N, sel = Math.min(pp.doc, N) - 1, cell = Math.floor(Math.min((g.w - 40) / N, (g.h - 30) / N)), x0 = 34 + (g.w - 40 - cell * N) / 2, ctx = g.ctx;
        ctx.font = '11px "IBM Plex Mono", monospace';
        for (let i = 0; i < N; i++) { ctx.fillStyle = i === sel ? col.c1 : col.muted; ctx.fillText('D' + (i + 1), x0 - 28, 24 + i * cell + cell / 2 + 4); ctx.textAlign = 'center'; ctx.fillText('D' + (i + 1), x0 + i * cell + cell / 2, 16); ctx.textAlign = 'left'; }
        Lab.drawCells(ctx, M.S.flat(), N, N, x0, 24, cell, col, { lo: 0, hi: 1, numbers: true, tint: true, fmt: (v) => v.toFixed(2) });
        ctx.strokeStyle = col.c1; ctx.lineWidth = 2; ctx.strokeRect(x0, 24 + sel * cell, N * cell, cell);
      } } };
  },
  statusText: (d, m) => `Built a ${m.N} × ${m.vocab.length} table`
});
'''))

# ---------------------------------------------------------------- 5.2
PAGES.append(dict(
id='tokenization', num='5.2', level='Core', task='Splitting text', name='Tokenisation and byte-pair encoding', short='Tokenisation (BPE)',
lead='Language models do not read letters or whole words: they read tokens, pieces in between. Byte-pair encoding (BPE) builds those pieces from data by repeatedly gluing together the two symbols that most often sit side by side. Common words end up as one token, rare words as a few.',
how=[
 'Start with every word split into single characters, plus an end-of-word marker ▁.',
 'Count every pair of neighbouring symbols across the text, weighted by how often each word appears.',
 'Merge the most frequent pair into one new symbol everywhere. That is one merge, and the vocabulary grows by one.',
 'Repeat. After a few hundred thousand merges on real text, you get the vocabulary of a model such as GPT.',
 'An unseen word is never a problem: it is split into smaller known pieces, down to single characters if needed.',
 'Whole-word tokens need a huge vocabulary and fail on new words; single characters make texts very long. BPE sits in between.'],
tries=[
 'Drag the merges slider from 0 upwards. Which pieces appear first?',
 'Type a word that is not in the text into "Try a new word". How does BPE split it? What does whole-word mode do?',
 'Use the word-family preset. Do -er and -est become tokens?',
 'Watch the chart: how fast does the token count drop for the first merges, and for the last ones?'],
script=r'''
const PRESETS = {
  english: { label: 'A paragraph', text: 'the model reads the text as tokens. the tokens are pieces of words. common words become one token and rarer words become several tokens. the reader learns the pieces from the text itself, so the tokens fit the language they were learned from.' },
  family: { label: 'Word families', text: 'low lower lowest slow slower slowest new newer newest wide wider widest fast faster fastest tall taller tallest small smaller smallest kind kinder kindest' },
  numbers: { label: 'Numbers and code', text: 'x = 1200 + 1250 ; y = 1200 * 2 ; print ( x + y ) ; total = total + 1200 ; print ( total )' } };
const sets = {}; Object.keys(PRESETS).forEach((k) => { sets[k] = { label: PRESETS[k].label, dim: 0, gen: () => ({ X: [0, 0], y: [0, 0] }), thumb(c, col) { c.fillStyle = col.ink; c.font = '14px "IBM Plex Mono", monospace'; const w = PRESETS[k].text.split(' '); for (let i = 0; i < 5; i++) c.fillText(w.slice(i * 2, i * 2 + 2).join(' ').slice(0, 14), 8, 26 + i * 26); } }; });
let lastKey = null, B = null;
const words = (t) => String(t).toLowerCase().split(/\s+/).filter(Boolean);
function learn(text, maxM) {
  const freq = {}; words(text).forEach((w) => { freq[w] = (freq[w] || 0) + 1; });
  let segs = Object.keys(freq).map((w) => ({ w, f: freq[w], s: [...w, '▁'] }));
  const merges = [], counts = [], base = new Set(); segs.forEach((x) => x.s.forEach((c) => base.add(c)));
  const total = () => segs.reduce((a, x) => a + x.f * x.s.length, 0);
  counts.push(total());
  for (let m = 0; m < maxM; m++) {
    const pc = new Map(); segs.forEach((x) => { for (let i = 0; i < x.s.length - 1; i++) { const k = x.s[i] + '\u0001' + x.s[i + 1]; pc.set(k, (pc.get(k) || 0) + x.f); } });
    let best = null, bc = 1; pc.forEach((c, k) => { if (c > bc || (c === bc && best !== null && k < best)) { best = k; bc = c; } });
    if (!best) break;
    const [a, b] = best.split('\u0001'); merges.push({ a, b, c: bc });
    segs.forEach((x) => { const o = []; for (let i = 0; i < x.s.length; i++) { if (i < x.s.length - 1 && x.s[i] === a && x.s[i + 1] === b) { o.push(a + b); i++; } else o.push(x.s[i]); } x.s = o; });
    counts.push(total());
  }
  return { merges, counts, base: base.size, freq };
}
function apply(word, k) { let s = [...word, '▁']; for (let m = 0; m < k && m < B.merges.length; m++) { const { a, b } = B.merges[m], o = []; for (let i = 0; i < s.length; i++) { if (i < s.length - 1 && s[i] === a && s[i + 1] === b) { o.push(a + b); i++; } else o.push(s[i]); } s = o; } return s; }
function tokenise(text, p) {
  return words(text).map((w) => p.method === 'word' ? [B.freq[w] ? w + '▁' : '[UNK]'] : apply(w, p.method === 'char' ? 0 : p.merges));
}
const hue = (t) => { let h = 0; for (const ch of t) h = (h * 31 + ch.charCodeAt(0)) % 997; return h % 8; };
Lab.unsup({ id: 'tokenization', sets, defaults: { dataset: 'english' }, auto: true,
  dataFields: { hide: ['n', 'noise', 'test'], noReseed: true },
  mainKind: 'custom', mainAspect: 0.5, mainTitle: (d, p) => `The text as ${p.method === 'bpe' ? `BPE tokens after ${p.merges} merges` : p.method === 'char' ? 'single characters' : 'whole words'}`,
  legend: () => '<span class="sw">▁ marks the end of a word</span><span class="sw">each colour is one token type</span>',
  readout: () => 'Each box is one token, the unit a language model reads.',
  params: [
    { id: 'text', label: 'Training text', type: 'text', rows: 5, value: PRESETS.english.text },
    { id: 'method', label: 'Tokeniser', type: 'select', value: 'bpe', live: true, options: [['char', 'Characters'], ['bpe', 'Byte-pair encoding (BPE)'], ['word', 'Whole words']] },
    { id: 'merges', label: 'Number of merges', type: 'range', min: 0, max: 120, step: 1, value: 30, live: true, when: (p) => p.method === 'bpe' },
    { id: 'probe', label: 'Try a new word', type: 'text', rows: 1, value: 'unreadable tokenisers', live: true }
  ],
  drawMain(g, col, data, p) {
    if (!B) return; const toks = []; tokenise(p.text, p).forEach((ws) => ws.forEach((t) => toks.push({ text: t, bg: t === '[UNK]' ? col.bad : Lab.kcol(hue(t), 0.22) })));
    const r = Lab.chips(g.ctx, toks, 8, 8, g.w - 16, col, { size: 13, gap: 3 });
    if (r.bottom > g.h) { g.ctx.fillStyle = col.plot; g.ctx.fillRect(0, g.h - 26, g.w, 26); g.ctx.fillStyle = col.muted; g.ctx.font = '12px "IBM Plex Sans", sans-serif'; g.ctx.fillText('… more tokens below the fold (see the token count)', 10, g.h - 9); }
  },
  fit(X, p, ctx) {
    if (ctx.key !== lastKey) { if (lastKey !== null) { ctx.api.setParam('text', PRESETS[ctx.key].text); p.text = PRESETS[ctx.key].text; } lastKey = ctx.key; }
    B = learn(p.text, 120);
    return {
      results(data, pp) {
        const k = pp.method === 'bpe' ? Math.min(pp.merges, B.merges.length) : 0, toks = tokenise(pp.text, pp).flat(), nw = words(pp.text).length;
        const vocab = pp.method === 'word' ? Object.keys(B.freq).length : B.base + k, chars = words(pp.text).join('').length + nw;
        const probe = words(pp.probe).map((w) => tokenise(w, pp)[0]);
        return `<div class="tiles"><div class="tile test"><span class="k">Tokens in the text</span><span class="v">${toks.length}</span><span class="s">${nw} words, ${chars} characters</span></div><div class="tile"><span class="k">Vocabulary size</span><span class="v">${vocab}</span><span class="s">${pp.method === 'bpe' ? B.base + ' characters + ' + k + ' merges' : pp.method === 'word' ? 'one entry per distinct word' : 'distinct characters'}</span></div></div>` +
          `<h3>Your new word${probe.length > 1 ? 's' : ''}</h3><p class="mono">${probe.map((ts) => ts.map((t) => `<span class="tok"${t === '[UNK]' ? ' style="background:var(--bad);color:#fff"' : ''}>${Lab.esc(t)}</span>`).join('')).join(' &nbsp; ') || '(type something)'}</p>` +
          (pp.method === 'bpe' && k ? `<h3>Latest merges</h3><p class="mono" style="line-height:1.8">${B.merges.slice(Math.max(0, k - 6), k).reverse().map((m, i) => `${k - i}. ${Lab.esc(m.a)} + ${Lab.esc(m.b)} → <b>${Lab.esc(m.a + m.b)}</b> <span style="color:var(--muted)">(${m.c}×)</span>`).join('<br>')}</p>` : '');
      },
      info: () => `<h3>All merges, in order</h3><p class="mono" style="line-height:1.7">${B.merges.map((m, i) => `${i + 1}:${Lab.esc(m.a + m.b)}`).join(' ')}</p><p>${B.merges.length < 120 ? `After ${B.merges.length} merges no pair appears twice, so BPE stops.` : ''}</p>`,
      get charts() { return [{ title: 'Tokens needed for the whole text, by number of merges', series: [{ label: 'tokens', values: B.counts, color: 'c0' }], xs: B.counts.map((_, i) => i), xlabel: 'merges', yMin: 0, note: 'Each merge saves as many tokens as the pair appeared. Early merges catch very common pairs; later ones save less and less.' }]; } };
  },
  statusText: () => 'Learned the merges'
});
'''))

# ---------------------------------------------------------------- 5.3
PAGES.append(dict(
id='n-gram', num='5.3', level='Core', task='Predicting the next word', name='N-gram language models', short='N-gram models',
lead='A language model guesses the next word. The oldest way is to count: after "once upon a", which words came next in the training text, and how often? An n-gram model looks back n − 1 words. Short memory gives nonsense; long memory starts copying the text word for word.',
how=[
 'Slide a window over the training text and count every run of n words (or characters).',
 'To predict, look at the last n − 1 words and turn the counts of what followed them into probabilities.',
 'Generate by picking a next word with those probabilities, adding it, and repeating.',
 'If the last n − 1 words never appeared in training, back off: use a shorter context instead (shown in orange).',
 'Bigger n means more grammatical text, but also more copying: with so few examples per context, there is often only one option.',
 'Large language models do the same job, predicting the next token, but with a network that generalises instead of a lookup table.'],
tries=[
 'Generate with n = 1. Are the words at least the right ones? Is the order meaningful?',
 'Go to n = 3 and n = 5. How much of the output is highlighted as copied word for word?',
 'Switch to characters with n = 4. Does it invent new words?',
 'Change the start words to something the text never says. What happens with backing off?'],
script=r'''
const PRESETS = {
  story: { label: 'A short story', text: 'once upon a time a small fox lived at the edge of a dark forest . every morning the fox walked to the river to drink . one morning the fox met an old crow at the river . the crow said that the forest was full of food . the fox did not trust the crow . the fox walked back to the forest and found nothing . the next morning the fox met the crow again . this time the fox listened . the crow showed the fox a tree full of apples . the fox ate the apples and thanked the crow . from that day the fox and the crow were friends . every morning they walked to the river together .' },
  weather: { label: 'Weather reports', gen: true },
  recipes: { label: 'Recipe steps', gen: true } };
function generated(key) {
  const r = Lab.rng(key === 'weather' ? 5 : 9), pick = (a) => a[Math.floor(r() * a.length)], out = [];
  for (let i = 0; i < 60; i++) {
    if (key === 'weather') out.push(`${pick(['today', 'tomorrow', 'tonight', 'this morning'])} it will be ${pick(['cold', 'warm', 'wet', 'windy', 'sunny'])} in the ${pick(['north', 'south', 'east', 'west'])} with ${pick(['light rain', 'heavy rain', 'clear skies', 'strong winds', 'some cloud'])} .`);
    else out.push(`${pick(['add', 'stir in', 'chop', 'mix'])} the ${pick(['onion', 'garlic', 'butter', 'flour', 'sugar', 'eggs'])} ${pick(['and cook for five minutes', 'and stir well', 'into the bowl', 'with a pinch of salt', 'until it is smooth'])} .`);
  }
  return out.join(' ');
}
Object.keys(PRESETS).forEach((k) => { if (PRESETS[k].gen) PRESETS[k].text = generated(k); });
const sets = {}; Object.keys(PRESETS).forEach((k) => { sets[k] = { label: PRESETS[k].label, dim: 0, gen: () => ({ X: [0, 0], y: [0, 0] }), thumb(c, col) { c.fillStyle = col.ink; c.font = '14px "IBM Plex Mono", monospace'; const w = PRESETS[k].text.split(' '); for (let i = 0; i < 5; i++) c.fillText(w.slice(i * 2, i * 2 + 2).join(' ').slice(0, 14), 8, 26 + i * 26); } }; });
let lastKey = null, G = null;
const split = (t, lvl) => lvl === 'char' ? [...String(t).toLowerCase().replace(/\s+/g, ' ')] : String(t).toLowerCase().split(/\s+/).filter(Boolean);
const J = (a) => a.join('\u0001');
function counts(toks, n) { const C = []; for (let k = 0; k < n; k++) { const m = new Map(); for (let i = k; i < toks.length; i++) { const key = J(toks.slice(i - k, i)); let e = m.get(key); if (!e) m.set(key, e = new Map()); e.set(toks[i], (e.get(toks[i]) || 0) + 1); } C.push(m); } return C; }
function nextDist(C, ctx, n) { for (let k = Math.min(n - 1, ctx.length); k >= 0; k--) { const e = C[k].get(J(ctx.slice(ctx.length - k))); if (e) return { e, k }; } return null; }
function generate(toks, C, p, start, seed) {
  const r = Lab.rng(seed), out = start.slice(), meta = start.map(() => ({ start: true }));
  for (let i = 0; i < p.len; i++) {
    const d = nextDist(C, out, p.n); if (!d) break; const items = [...d.e.entries()], tot = items.reduce((a, b) => a + b[1], 0);
    let w; if (p.samp === 'greedy') w = items.sort((a, b) => b[1] - a[1])[0][0]; else { let u = r() * tot; for (const [t, c] of items) { u -= c; if (u <= 0) { w = t; break; } } if (w === undefined) w = items[0][0]; }
    out.push(w); meta.push({ back: d.k < Math.min(p.n - 1, out.length - 1), opts: items.length });
  }
  const L = Math.max(4, p.n + 2), corpus = '\u0001' + J(toks) + '\u0001';
  out.forEach((t, i) => { if (meta[i].start || i < L - 1) return; if (corpus.includes('\u0001' + J(out.slice(i - L + 1, i + 1)) + '\u0001')) for (let j = i - L + 1; j <= i; j++) if (!meta[j].start) meta[j].copy = true; });
  return { out, meta };
}
Lab.unsup({ id: 'n-gram', sets, defaults: { dataset: 'story' }, auto: true,
  dataFields: { hide: ['n', 'noise', 'test'], noReseed: true },
  mainKind: 'custom', mainAspect: 0.62, mainTitle: (d, p) => `Generated text, ${p.n}-gram model on ${p.level === 'char' ? 'characters' : 'words'}`,
  legend: () => '<span class="sw"><span class="dot" style="background:var(--muted)"></span>your start</span><span class="sw"><span class="dot" style="background:var(--c2)"></span>copied word for word</span><span class="sw"><span class="dot" style="background:var(--c1)"></span>backed off</span><span class="sw"><span class="dot" style="background:var(--accent)"></span>new combination</span>',
  readout: () => 'Copied means this stretch of output appears exactly like this in the training text.',
  params: [
    { id: 'level', label: 'Tokens', type: 'select', value: 'word', options: [['word', 'Words'], ['char', 'Characters']] },
    { id: 'n', label: 'n (looks back n − 1 tokens)', type: 'range', min: 1, max: 6, step: 1, value: 2, live: true },
    { id: 'samp', label: 'Choosing the next token', type: 'select', value: 'sample', live: true, options: [['sample', 'Sample by probability'], ['greedy', 'Always the most likely']] },
    { id: 'start', label: 'Start with', type: 'text', rows: 1, value: 'the fox', live: true },
    { id: 'len', label: 'Tokens to generate', type: 'range', min: 10, max: 120, step: 5, value: 40, live: true },
    { id: 'draw', label: 'Random draw', type: 'range', min: 1, max: 20, step: 1, value: 1, live: true, when: (p) => p.samp === 'sample' }
  ],
  drawMain(g, col, data, p) {
    if (!G) return; const r = generate(G.toks, G.C(p.n), p, split(p.start, p.level).filter((t) => p.level === 'char' || t), p.draw), ch = p.level === 'char';
    const toks = r.out.map((t, i) => { const m = r.meta[i]; return { text: ch ? (t === ' ' ? '␣' : t) : t, bg: m.start ? col.grid : m.back ? Lab.kcol(1, 0.3) : m.copy ? Lab.kcol(2, 0.28) : Lab.kcol(0, 0.2) }; });
    Lab.chips(g.ctx, toks, 8, 8, g.w - 16, col, { size: ch ? 14 : 13, gap: ch ? 1 : 3 });
  },
  fit(X, p, ctx) {
    if (ctx.key !== lastKey) { lastKey = ctx.key; }
    const toks = split(PRESETS[ctx.key].text, p.level), cache = {};
    G = { toks, C: (n) => cache[n] || (cache[n] = counts(toks, n)) };
    const study = [1, 2, 3, 4, 5, 6].map((n) => { let cp = 0, tot = 0, bk = 0; for (let s = 1; s <= 5; s++) { const r = generate(toks, G.C(n), Object.assign({}, p, { n, len: 60, samp: 'sample' }), toks.slice(0, Math.min(n - 1, 2) || 1), s); r.meta.forEach((m) => { if (m.start) return; tot++; if (m.copy) cp++; if (m.back) bk++; }); } return { cp: cp / Math.max(1, tot), bk: bk / Math.max(1, tot) }; });
    return {
      results(data, pp) {
        const C = G.C(pp.n), start = split(pp.start, pp.level), d = nextDist(C, start, pp.n), r = generate(toks, C, pp, start, pp.draw), gen = r.meta.filter((m) => !m.start);
        const items = d ? [...d.e.entries()].sort((a, b) => b[1] - a[1]) : [], tot = items.reduce((a, b) => a + b[1], 0);
        return `<div class="tiles"><div class="tile"><span class="k">Training text</span><span class="v">${toks.length}</span><span class="s">${pp.level === 'char' ? 'characters' : 'words'}, ${new Set(toks).size} distinct</span></div><div class="tile"><span class="k">Contexts seen</span><span class="v">${C[pp.n - 1].size}</span><span class="s">different runs of ${pp.n - 1} token${pp.n === 2 ? '' : 's'}</span></div>` +
          `<div class="tile test"><span class="k">Copied word for word</span><span class="v">${Math.round(100 * gen.filter((m) => m.copy).length / Math.max(1, gen.length))}%</span><span class="s">of the generated tokens</span></div><div class="tile"><span class="k">Backed off</span><span class="v">${gen.filter((m) => m.back).length}</span><span class="s">times the context was new</span></div></div>` +
          `<h3>What comes after "${Lab.esc(start.slice(-(pp.n - 1) || start.length).join(pp.level === 'char' ? '' : ' ').slice(-30))}"${d && d.k < pp.n - 1 ? ' (backed off)' : ''}</h3>` + (items.length ? Lab.probBars(items.map((x) => x[1] / tot), items.map((x) => Lab.esc(x[0] === ' ' ? '␣' : x[0])), 6) : '<p>Nothing: this start never appears.</p>');
      },
      info: (data, pp) => `<h3>The probability</h3><p class="mono">P(next | last ${pp.n - 1}) = count(last ${pp.n - 1} + next) ÷ count(last ${pp.n - 1})</p><p>Every probability comes straight from counts in the training text. There is no learning beyond counting, so the model can only ever produce runs of ${pp.n} tokens it has already seen.</p>`,
      charts: [{ title: 'Share of output copied word for word, by n', series: [{ label: 'copied', values: study.map((s) => s.cp), color: 'c2' }, { label: 'backed off', values: study.map((s) => s.bk), color: 'c1' }], xs: [1, 2, 3, 4, 5, 6], xlabel: 'n', yMin: 0, yMax: 1, note: '<span class="cls" style="background:var(--c2)"></span>copied <span class="cls" style="background:var(--c1)"></span>backed off (5 samples of 60 tokens each)' }] };
  },
  statusText: () => 'Counted every run of tokens'
});
'''))

# ---------------------------------------------------------------- 5.4
PAGES.append(dict(
id='word-embeddings', num='5.4', level='Plus', task='Meaning as a direction', name='Word embeddings', short='Word embeddings',
lead='"You shall know a word by the company it keeps." Words used in the same contexts get similar vectors. Do that over enough text and directions in the space start to mean something: the step from man to woman is about the same as the step from king to queen.',
how=[
 'The training text here is generated: sentences about royals, people, animals and food. Each word keeps its own kind of company ("she" or "he", "palace" or "village", "young" or "old").',
 'Count which words appear within a small window of each other.',
 'PPMI turns counts into "how much more often than chance". SVD then squeezes each row into a short vector (the embedding).',
 'Skip-gram (word2vec) learns the vectors directly: nudge a word\'s vector towards its real neighbours and away from random words.',
 'Similar words have a high cosine similarity. Analogies are vector sums: king − man + woman ≈ queen.',
 'The map is a 2-D shadow of the vectors (PCA). The analogies and neighbours use all dimensions.'],
tries=[
 'Check king − man + woman. Then try prince − boy + girl.',
 'Switch to raw counts. Do the clusters and analogies get worse? Why do frequent words dominate?',
 'Shrink the vectors to 2 dimensions. Which analogies break?',
 'Use a window of 1, then 4. Which words move closer together?'],
script=r'''
const PEOPLE = { king: ['m', 'royal', 'old'], queen: ['f', 'royal', 'old'], prince: ['m', 'royal', 'young'], princess: ['f', 'royal', 'young'], man: ['m', 'common', 'old'], woman: ['f', 'common', 'old'], boy: ['m', 'common', 'young'], girl: ['f', 'common', 'young'] };
const ANIMALS = ['cat', 'dog', 'horse', 'cow'], FOOD = ['bread', 'cheese', 'apple', 'soup'];
const GROUP = {}; Object.keys(PEOPLE).forEach((w) => { GROUP[w] = PEOPLE[w][1] === 'royal' ? 0 : 1; }); ANIMALS.forEach((w) => { GROUP[w] = 2; }); FOOD.forEach((w) => { GROUP[w] = 3; });
const TARGETS = Object.keys(GROUP);
function corpus(n, r) {
  const pick = (a) => a[Math.floor(r() * a.length)], S = [];
  for (let i = 0; i < n; i++) {
    const t = r();
    if (t < 0.6) { const p = pick(Object.keys(PEOPLE)), [g, k, a] = PEOPLE[p], pr = g === 'm' ? 'he' : 'she', w = ['the', p];
      const f = pick([0, 1, 2]);
      if (f === 0) w.push('said', pr, 'was', pick(g === 'm' ? ['his', 'him'] : ['her', 'hers']));
      if (f === 1) w.push(k === 'royal' ? pick(['lives in the palace', 'wears a crown', 'rules the land']) : pick(['lives in the village', 'works on the farm', 'sells at the market']));
      if (f === 2) w.push(a === 'young' ? pick(['is young and plays', 'goes to school', 'is a child']) : pick(['is old and wise', 'is an adult', 'goes to work']));
      if (r() < 0.3) w.push('and eats', pick(FOOD));
      S.push(w.join(' ').split(' '));
    } else if (t < 0.8) S.push(['the', pick(ANIMALS), pick(['eats grass', 'sleeps in the barn', 'runs in the field', 'chases the ball']).split(' ')].flat());
    else S.push(['we', pick(['eat the', 'cook the', 'buy the']), pick(FOOD), pick(['for dinner', 'at lunch', 'with butter'])].join(' ').split(' '));
  }
  return S;
}
function topEig(A, n, k, iters) {
  const vecs = [], vals = [], M = A.map((r) => r.slice());
  for (let c = 0; c < k; c++) {
    let v = Array.from({ length: n }, (_, i) => Math.sin(i * 7.3 + c * 1.7) + 0.01), lam = 0;
    for (let it = 0; it < iters; it++) { const w = new Array(n).fill(0); for (let i = 0; i < n; i++) { let s = 0; for (let j = 0; j < n; j++) s += M[i][j] * v[j]; w[i] = s; } const nr = Math.hypot(...w) || 1; lam = nr; v = w.map((x) => x / nr); }
    let rq = 0; for (let i = 0; i < n; i++) { let s = 0; for (let j = 0; j < n; j++) s += M[i][j] * v[j]; rq += v[i] * s; }
    vecs.push(v); vals.push(rq); for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) M[i][j] -= rq * v[i] * v[j];
  }
  return { vecs, vals };
}
const cos = (a, b) => { let d = 0, x = 0, y = 0; for (let i = 0; i < a.length; i++) { d += a[i] * b[i]; x += a[i] * a[i]; y += b[i] * b[i]; } return x && y ? d / Math.sqrt(x * y) : 0; };
function embed(S, p, r) {
  const vocab = [...new Set(S.flat())].sort(), id = {}; vocab.forEach((w, i) => { id[w] = i; }); const V = vocab.length, W = p.window;
  if (p.method === 'skipgram') {
    const d = p.dims, E = vocab.map(() => Array.from({ length: d }, () => (r() - 0.5) / d)), C = vocab.map(() => new Array(d).fill(0)), freq = new Array(V).fill(0);
    S.forEach((s) => s.forEach((w) => freq[id[w]]++)); const table = []; freq.forEach((f, i) => { for (let k = 0; k < Math.ceil(Math.pow(f, 0.75)); k++) table.push(i); });
    const sg = (x) => 1 / (1 + Math.exp(-x));
    for (let ep = 0; ep < 6; ep++) { const lr = 0.05 * (1 - ep / 6) + 0.005; S.forEach((s) => s.forEach((w, i) => { for (let j = Math.max(0, i - W); j <= Math.min(s.length - 1, i + W); j++) { if (j === i) continue; const a = E[id[w]];
      [[id[s[j]], 1], ...[0, 1, 2].map(() => [table[Math.floor(r() * table.length)], 0])].forEach(([c, lab]) => { const b = C[c]; let z = 0; for (let k = 0; k < d; k++) z += a[k] * b[k]; const gq = (lab - sg(z)) * lr; for (let k = 0; k < d; k++) { const ak = a[k]; a[k] += gq * b[k]; b[k] += gq * ak; } }); } })); }
    return { vocab, id, E };
  }
  const Cn = vocab.map(() => new Array(V).fill(0)); S.forEach((s) => s.forEach((w, i) => { for (let j = Math.max(0, i - W); j <= Math.min(s.length - 1, i + W); j++) if (j !== i) Cn[id[w]][id[s[j]]]++; }));
  let M = Cn;
  if (p.method === 'ppmi') { const tot = Cn.flat().reduce((a, b) => a + b, 0), rs = Cn.map((r) => r.reduce((a, b) => a + b, 0)), cs = vocab.map((_, j) => Cn.reduce((a, r) => a + r[j], 0) ** 0.75), cst = cs.reduce((a, b) => a + b, 0);
    M = Cn.map((r, i) => r.map((c, j) => c ? Math.max(0, Math.log((c / tot) / ((rs[i] / tot) * (cs[j] / cst)))) : 0)); }
  const A = M.map((ri) => M.map((rj) => ri.reduce((a, v, k) => a + v * rj[k], 0)));
  const { vecs, vals } = topEig(A, V, p.dims, 60);
  return { vocab, id, E: vocab.map((_, i) => vecs.map((v, c) => v[i] * Math.pow(Math.max(0, vals[c]), 0.25))) };
}
const sets = { royals: { label: 'Royals, people, animals, food', dim: 0, gen: (n, s, r) => ({ X: corpus(n, r), y: new Array(n).fill(0) }), thumb(c, col) { [['king', 30, 40], ['queen', 80, 70], ['man', 25, 100], ['woman', 75, 128]].forEach(([w, x, y], i) => { c.fillStyle = Lab.kcol(i < 2 ? 0 : 1, 1); c.beginPath(); c.arc(x, y, 5, 0, 7); c.fill(); c.fillStyle = col.ink; c.font = '13px sans-serif'; c.fillText(w, x + 8, y + 4); }); } } };
let EM = null, P2 = null;
Lab.unsup({ id: 'word-embeddings', sets, defaults: { dataset: 'royals', n: 900, noise: 0, test: 0 }, slow: true, slowText: 'Learning the word vectors…',
  dataFields: { hide: ['noise', 'test'], n: 'Sentences', nShort: 'Sentences', nMin: 200, nMax: 2000, nStep: 100 },
  mainKind: 'custom', mainAspect: 0.78, mainTitle: (d, p) => `Map of the people words: ${p.dims}-D vectors flattened to 2-D`,
  legend: () => ['royals', 'people', 'animals', 'food'].map((n, i) => `<span class="sw"><span class="dot" style="background:var(--k${i})"></span>${n}</span>`).join('') + '<span class="sw"><span class="dot" style="background:var(--muted)"></span>context word</span>',
  readout: () => 'Arrows: the step from b to a, copied onto c.',
  params: [
    { id: 'method', label: 'Method', type: 'select', value: 'ppmi', options: [['ppmi', 'Co-occurrence + PPMI + SVD'], ['counts', 'Raw co-occurrence counts + SVD'], ['skipgram', 'Skip-gram (word2vec)']] },
    { id: 'window', label: 'Context window (words each side)', type: 'range', min: 1, max: 4, step: 1, value: 2 },
    { id: 'dims', label: 'Vector length (dimensions)', type: 'range', min: 2, max: 20, step: 1, value: 10 },
    { id: 'a', label: 'Analogy: a', type: 'select', value: 'king', live: true, options: TARGETS.map((w) => [w, w]) },
    { id: 'b', label: '− b', type: 'select', value: 'man', live: true, options: TARGETS.map((w) => [w, w]) },
    { id: 'c', label: '+ c', type: 'select', value: 'woman', live: true, options: TARGETS.map((w) => [w, w]) },
    { id: 'ctxw', label: 'Also show animals, food and context words', type: 'check', value: false, live: true }
  ],
  drawMain(g, col, data, p) {
    if (!EM) return; const ctx = g.ctx, show = EM.vocab.map((w, i) => i).filter((i) => p.ctxw || GROUP[EM.vocab[i]] <= 1);
    const xs = show.map((i) => P2[i][0]), ys = show.map((i) => P2[i][1]), x0 = Math.min(...xs), x1 = Math.max(...xs), y0 = Math.min(...ys), y1 = Math.max(...ys);
    const X = (v) => 40 + (v - x0) / (x1 - x0 || 1) * (g.w - 110), Y = (v) => 20 + (1 - (v - y0) / (y1 - y0 || 1)) * (g.h - 40);
    const an = analogy(p), arrow = (a, b, c) => { const ax = X(P2[a][0]), ay = Y(P2[a][1]), bx = X(P2[b][0]), by = Y(P2[b][1]); ctx.strokeStyle = c; ctx.lineWidth = 2; ctx.beginPath(); ctx.moveTo(ax, ay); ctx.lineTo(bx, by); ctx.stroke(); const t = Math.atan2(by - ay, bx - ax); ctx.beginPath(); ctx.moveTo(bx, by); ctx.lineTo(bx - 9 * Math.cos(t - 0.4), by - 9 * Math.sin(t - 0.4)); ctx.lineTo(bx - 9 * Math.cos(t + 0.4), by - 9 * Math.sin(t + 0.4)); ctx.fill(); };
    ctx.fillStyle = col.accent; arrow(EM.id[p.b], EM.id[p.a], col.accent); if (an.best) { ctx.fillStyle = col.c1; arrow(EM.id[p.c], EM.id[an.best[0]], col.c1); }
    show.forEach((i) => { const w = EM.vocab[i], gr = GROUP[w], x = X(P2[i][0]), y = Y(P2[i][1]); ctx.fillStyle = gr === undefined ? col.muted : Lab.kcol(gr, 1); ctx.beginPath(); ctx.arc(x, y, gr === undefined ? 2.5 : 5, 0, 7); ctx.fill();
      ctx.font = gr === undefined ? '10.5px "IBM Plex Sans", sans-serif' : '600 12.5px "IBM Plex Sans", sans-serif'; ctx.fillStyle = gr === undefined ? col.muted : col.ink; ctx.fillText(w, x + 7, y + 4); });
  },
  fit(X, p, ctx) {
    EM = embed(X, p, ctx.rng);
    const E = EM.E, d = E[0].length, mean = new Array(d).fill(0), T = Object.keys(PEOPLE).map((w) => EM.id[w]); T.forEach((i) => E[i].forEach((v, k) => { mean[k] += v / T.length; }));
    const Cv = Array.from({ length: d }, (_, a) => Array.from({ length: d }, (_, b) => T.reduce((s, i) => s + (E[i][a] - mean[a]) * (E[i][b] - mean[b]), 0)));
    const pc = topEig(Cv, d, Math.min(2, d), 80).vecs; P2 = E.map((v) => pc.map((u) => v.reduce((s, x, k) => s + (x - mean[k]) * u[k], 0)).concat([0]).slice(0, 2));
    const tests = [['king', 'man', 'woman', 'queen'], ['prince', 'boy', 'girl', 'princess'], ['queen', 'woman', 'man', 'king'], ['king', 'queen', 'princess', 'prince'], ['man', 'boy', 'girl', 'woman'], ['princess', 'girl', 'boy', 'prince']];
    const score = tests.filter((t) => { const r = analogy({ a: t[0], b: t[1], c: t[2] }); return r.best && r.best[0] === t[3]; }).length;
    return {
      results(data, pp) {
        const r = analogy(pp);
        return `<div class="tiles"><div class="tile test"><span class="k">${pp.a} − ${pp.b} + ${pp.c} =</span><span class="v">${r.best ? r.best[0] : '–'}</span><span class="s">cosine ${r.best ? r.best[1].toFixed(2) : ''}</span></div><div class="tile"><span class="k">Analogy test</span><span class="v">${score} / ${tests.length}</span><span class="s">king:queen, prince:princess …</span></div></div>` +
          `<h3>Runners-up</h3>` + Lab.probBars(r.list.slice(0, 5).map((x) => Math.max(0, x[1])), r.list.slice(0, 5).map((x) => x[0]));
      },
      info: () => `<h3>The analogy test</h3><p class="mono" style="line-height:1.7">${tests.map((t) => { const r = analogy({ a: t[0], b: t[1], c: t[2] }); return `${t[0]} − ${t[1]} + ${t[2]} → <b style="color:var(${r.best && r.best[0] === t[3] ? '--good' : '--bad'})">${r.best ? r.best[0] : '?'}</b>`; }).join('<br>')}</p><p>Vocabulary: ${EM.vocab.length} words, each a vector of ${d} numbers.</p>`,
      second: { title: 'Nearest words to a (cosine similarity)', aspect: 0.78, draw(g, col, data, pp) {
        const a = E[EM.id[pp.a]], L = TARGETS.filter((w) => w !== pp.a).map((w) => [w, cos(a, E[EM.id[w]])]).sort((x, y) => y[1] - x[1]).slice(0, 10), ctx = g.ctx, rh = Math.min(26, (g.h - 30) / L.length);
        ctx.font = '12.5px "IBM Plex Sans", sans-serif'; ctx.fillStyle = col.ink; ctx.fillText(`nearest to "${pp.a}"`, 8, 14);
        L.forEach(([w, v], i) => { const y = 26 + i * rh; ctx.fillStyle = col.ink; ctx.fillText(w, 8, y + rh * 0.6); ctx.fillStyle = Lab.kcol(GROUP[w], 0.85); ctx.fillRect(90, y + 3, Math.max(1, (g.w - 150) * Math.max(0, v)), rh - 7); ctx.fillStyle = col.muted; ctx.fillText(v.toFixed(2), g.w - 48, y + rh * 0.6); });
      } } };
  },
  statusText: (d) => `Learned vectors from ${d.Xtr.length} sentences`
});
function analogy(p) {
  if (!EM) return { list: [] }; const E = EM.E, v = E[EM.id[p.a]].map((x, k) => x - E[EM.id[p.b]][k] + E[EM.id[p.c]][k]);
  const list = TARGETS.filter((w) => w !== p.a && w !== p.b && w !== p.c).map((w) => [w, cos(v, E[EM.id[w]])]).sort((x, y) => y[1] - x[1]);
  return { list, best: list[0] };
}
'''))
