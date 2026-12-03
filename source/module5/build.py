import sys, os, shutil, zipfile
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
ENG = os.path.join(ROOT, 'engine'); sys.path.insert(0, ENG); sys.path.insert(0, HERE)
from build_common import build
from make_index_common import page
from pages_a import PAGES as A
from pages_b import PAGES as B

N = 5; BACK = "Module 5: Text and sequence models"
ASSETS = ['lab.css', 'lab.js', 'lab2.js', 'seq.js', 'labkit.js']
SCRIPTS = ['lab.js', 'lab2.js', 'seq.js', 'labkit.js']
PAGES = A + B
OUT = os.path.join(ROOT, f'module{N}'); LOC = os.path.join(ROOT, f'module{N}-local', f'module{N}')
for d in (OUT, LOC): os.makedirs(d, exist_ok=True)
build(OUT, PAGES, BACK, SCRIPTS)

HERO = r'''    // Decorative hero: a row of word chips, an unrolled chain of hidden states, and next-word bars.
    const WD = ['the', 'film', 'was', 'not', 'good'];
    ctx.font = '600 17px "IBM Plex Mono", monospace';
    WD.forEach((w, i) => { const x = 30 + i * 80; ctx.fillStyle = i === 3 ? col(1) : line; ctx.globalAlpha = i === 3 ? 0.9 : 1; ctx.fillRect(x, 60, 70, 34); ctx.globalAlpha = 1; ctx.fillStyle = i === 3 ? bg : ink; ctx.fillText(w, x + 8, 83);
      ctx.strokeStyle = ink; ctx.lineWidth = 2; ctx.beginPath(); ctx.moveTo(x + 35, 96); ctx.lineTo(x + 35, 150); ctx.stroke();
      let s = i * 3 + 1; for (let j = 0; j < 5; j++) { s = (s * 16807) % 2147483647; const v = s / 2147483647; ctx.fillStyle = v > 0.5 ? acc : col(1); ctx.globalAlpha = 0.25 + 0.7 * Math.abs(v - 0.5) * 2; ctx.fillRect(x + 22, 155 + j * 22, 26, 20); } ctx.globalAlpha = 1;
      if (i < 4) { ctx.strokeStyle = acc; ctx.lineWidth = 3; ctx.beginPath(); ctx.moveTo(x + 52, 210); ctx.lineTo(x + 100, 210); ctx.stroke(); } });
    [['bad', 0.82], ['dull', 0.12], ['fun', 0.06]].forEach(([w, p], i) => { ctx.fillStyle = i ? line : acc; ctx.fillRect(140, 300 + i * 34, 240 * p, 22); ctx.fillStyle = ink; ctx.font = '16px "IBM Plex Sans", sans-serif'; ctx.fillText(w, 70, 317 + i * 34); });'''

P = {p['id']: p for p in PAGES}
def c(id, tag, desc, knobs): return (id, P[id]['num'], tag, P[id].get('short', P[id]['name']), desc, knobs)
html = page('Text and Sequences Lab', 'AI Playground · Module 5 of 12', 'Text and sequence models',
  'Eight hands-on labs on how machines read: text turned into numbers and tokens, counting models that predict the next word, word vectors with meaning, and recurrent networks that read in order and remember.',
  [('Pick or write the text', 'Every lab has presets, and most let you type your own documents, words or sentences.'),
   ('Set the model', 'Tokeniser, n, window, vector size, hidden units, gates, training gap and assumed probabilities.'),
   ('Train and look inside', 'Watch tokens form, see the hidden state change word by word, and test on sentences longer than any in training.')],
  [('Text as numbers', 'Before any model can read, text has to become numbers.', [
     c('bag-of-words', 'Core', 'Count words per document, weigh them with TF-IDF, and compare documents with cosine similarity.', 'weighting, stop words, your own text'),
     c('tokenization', 'Core', 'Watch byte-pair encoding glue letters into tokens, merge by merge, and split words it has never seen.', 'merges, tokeniser, new word'),
     c('word-embeddings', 'Plus', 'Learn word vectors from context and test analogies such as king − man + woman.', 'method, window, dimensions')]),
   ('Predicting what comes next', 'Language models guess the next token. Here are the first ways to do it.', [
     c('n-gram', 'Core', 'Count runs of n words, generate text, and see exactly where it starts copying the training text.', 'n, words or characters, start words'),
     c('hmm', 'Plus', 'Work out hidden weather or a loaded die from what you can see, with Viterbi and forward–backward.', 'assumed probabilities, click to change')]),
   ('Networks with memory', 'Read one token at a time, carry a memory, and turn a sequence into another.', [
     c('rnn', 'Core', 'An RNN reads reviews word by word. See its hidden state and where "not … good" gets forgotten.', 'hidden units, gap, your sentence'),
     c('lstm-gru', 'Plus', 'Gates that open and close keep a memory for longer. Compare with a plain RNN on long gaps.', 'cell, gate to show, gap'),
     c('seq2seq', 'Plus', 'An encoder squeezes letters into one vector and a decoder writes the answer. Long inputs break it.', 'context size, training length, task')])],
  '5.1 → 5.2 → 5.3 → 5.4, then 5.5 → 5.6 → 5.7. 5.8 can go anywhere after 5.3. Module 3 (backpropagation) helps before 5.5.', HERO)
open(os.path.join(OUT, 'index.html'), 'w').write(html)
for a in ASSETS: shutil.copy(os.path.join(ENG, a), OUT)
for f in os.listdir(OUT):
    if f.endswith(('.html', '.css', '.js')): shutil.copy(os.path.join(OUT, f), LOC)
z = os.path.join(ROOT, f'module{N}-local', f'module{N}.zip')
with zipfile.ZipFile(z, 'w', zipfile.ZIP_DEFLATED) as zf:
    for f in sorted(os.listdir(LOC)): zf.write(os.path.join(LOC, f), f'module{N}/{f}')
print('done', len(PAGES), 'pages')
