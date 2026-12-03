import sys
head = open('/home/user/module2/index.html').read().split('<div class="wrap">')[0]
head = head.replace('<title>Unsupervised Learning Lab</title>', '<title>{TITLE}</title>').replace('then three groups of algorithm cards', 'then groups of lab cards')

def card(id, num, tag, name, desc, knobs):
    return f'<a class="card" href="{id}.html"><div class="card-top"><span class="num">{num}</span><span class="tag">{tag}</span></div><h3>{name}</h3><p>{desc}</p><div class="knobs"><b>Knobs:</b> {knobs}</div></a>'

def page(title, eyebrow, h1, lead, flow, groups, note, hero_js):
    out = head.replace('{TITLE}', title) + '<div class="wrap">\n  <header class="hero">\n    <div>\n'
    out += f'      <p class="eyebrow">{eyebrow}</p>\n      <h1>{h1}</h1>\n      <p class="lead">{lead}</p>\n    </div>\n    <canvas id="hero" width="440" height="440" aria-hidden="true"></canvas>\n  </header>\n'
    out += '  <div class="flow" aria-label="How every lab works">\n' + ''.join(f'    <div><span class="n">{i+1}</span><h2>{h}</h2><p>{p}</p></div>\n' for i, (h, p) in enumerate(flow)) + '  </div>\n'
    for gi, (h, p, cards) in enumerate(groups):
        out += f'  <section class="group" aria-labelledby="g-{gi}"><div class="group-h"><h2 id="g-{gi}">{h}</h2><p>{p}</p></div><div class="cards">\n' + ''.join(card(*c) for c in cards) + '\n  </div></section>\n'
    out += f'  <p class="note"><strong>Suggested order:</strong> {note}</p>\n</div>\n\n<script>\n(function () {{\n  const cv = document.getElementById(\'hero\');\n  function draw() {{\n    const cs = getComputedStyle(document.documentElement), col = i => cs.getPropertyValue(\'--c\' + i).trim(), bg = cs.getPropertyValue(\'--plot\').trim(), ink = cs.getPropertyValue(\'--ink\').trim(), acc = cs.getPropertyValue(\'--accent\').trim(), line = cs.getPropertyValue(\'--line\').trim();\n    const ctx = cv.getContext(\'2d\'), W = 440;\n    ctx.fillStyle = bg; ctx.fillRect(0, 0, W, W);\n{hero_js}\n  }}\n  draw();\n  const mq = matchMedia(\'(prefers-color-scheme: dark)\'); if (mq.addEventListener) mq.addEventListener(\'change\', draw);\n  new MutationObserver(draw).observe(document.documentElement, {{ attributes: true, attributeFilter: [\'data-theme\'] }});\n}})();\n</script>\n'
    return out

HERO0 = r'''    // Decorative hero: loss contours (ellipses) and a zig-zag gradient-descent path to the minimum.
    ctx.lineWidth = 1.5;
    for (let k = 1; k <= 7; k++) { ctx.strokeStyle = line; ctx.beginPath(); ctx.ellipse(250, 230, k * 28, k * 13, -0.5, 0, 7); ctx.stroke(); }
    let x = 70, y = 330; const pts = [[x, y]];
    for (let i = 0; i < 9; i++) { const dx = 250 - x, dy = 230 - y; x += dx * 0.32 + (i % 2 ? 26 : -26) * Math.pow(0.7, i); y += dy * 0.32 + (i % 2 ? -30 : 30) * Math.pow(0.7, i); pts.push([x, y]); }
    ctx.strokeStyle = col(1); ctx.lineWidth = 3; ctx.beginPath(); pts.forEach((p, i) => i ? ctx.lineTo(p[0], p[1]) : ctx.moveTo(p[0], p[1])); ctx.stroke();
    pts.forEach(p => { ctx.fillStyle = col(1); ctx.beginPath(); ctx.arc(p[0], p[1], 5, 0, 7); ctx.fill(); });
    ctx.strokeStyle = ink; ctx.lineWidth = 3; ctx.beginPath(); ctx.moveTo(240, 230); ctx.lineTo(260, 230); ctx.moveTo(250, 220); ctx.lineTo(250, 240); ctx.stroke();'''

HERO3 = r'''    // Decorative hero: a small network, positive weights in accent, negative in orange.
    const S = [3, 5, 5, 2], P = S.map((n, l) => [...Array(n)].map((_, i) => [70 + l * 100, 220 + (i - (n - 1) / 2) * 70]));
    let s = 5; const r = () => { s = (s * 16807) % 2147483647; return s / 2147483647; };
    for (let l = 0; l < S.length - 1; l++) P[l].forEach(a => P[l + 1].forEach(b => { const w = r() * 2 - 1; ctx.strokeStyle = w > 0 ? acc : col(1); ctx.globalAlpha = 0.25 + 0.75 * Math.abs(w); ctx.lineWidth = 0.8 + 3 * Math.abs(w); ctx.beginPath(); ctx.moveTo(a[0], a[1]); ctx.lineTo(b[0], b[1]); ctx.stroke(); }));
    ctx.globalAlpha = 1;
    P.forEach(L => L.forEach(p => { ctx.fillStyle = bg; ctx.strokeStyle = ink; ctx.lineWidth = 2.5; ctx.beginPath(); ctx.arc(p[0], p[1], 15, 0, 7); ctx.fill(); ctx.stroke(); }));'''

M0 = page('Foundations Lab', 'AI Playground · Module 0 of 12', 'Foundations',
  'Eight hands-on labs on the ideas every later module builds on: data as points, distance, loss, gradient descent, honest testing, and the measures used to judge a model.',
  [('Choose the data', 'Pick a table or a shape: flowers, fruit, curves with outliers, rare classes, features on very different scales.'),
   ('Set the parameters', 'Distance measure, loss function, learning rate, folds, polynomial degree, decision threshold and more.'),
   ('Train and test', 'Fit on the training points, then check on held-out points, with charts that show why the result came out that way.')],
  [('Data and similarity', 'How a table turns into points, and how to say two points are alike.', [
     ('vectors', '0.1', 'Core', 'Data as vectors', 'Every row is a point. Pick the columns to plot and match unseen rows to their nearest neighbour.', 'columns, scaling, test row'),
     ('distance', '0.2', 'Core', 'Distance and similarity', 'Euclidean, Manhattan, Chebyshev and cosine: four ideas of "close", each with its own shape.', 'distance measure, k')]),
   ('Learning as minimising a loss', 'A model learns by making a number called the loss as small as possible.', [
     ('loss', '0.3', 'Core', 'Loss functions', 'Squared, absolute and Huber error. Drag a line by hand and watch the loss react, especially to outliers.', 'loss, δ, slope and intercept'),
     ('gradient-descent', '0.4', 'Core', 'Gradient descent', 'Walk downhill on the loss landscape. Replay every step of batch, stochastic, mini-batch and momentum.', 'method, learning rate, steps, start'),
     ('feature-scaling', '0.8', 'Plus', 'Feature scaling', 'One big feature turns the loss bowl into a thin valley. Standardise and watch training speed up.', 'scaling, learning rate, steps')]),
   ('Testing honestly', 'Judge a model on data it never saw, and pick the right number to judge it by.', [
     ('cross-validation', '0.5', 'Core', 'Train/test and cross-validation', 'Choose a polynomial degree with k folds, without peeking at the test set.', 'degree, number of folds'),
     ('bias-variance', '0.6', 'Plus', 'Bias and variance', 'Retrain on many fresh samples. Too simple is consistently wrong; too complex is all over the place.', 'degree, L2 penalty, samples'),
     ('metrics', '0.7', 'Core', 'Evaluation metrics', 'Precision, recall, F1 and the ROC curve, live as you slide the decision threshold.', 'threshold, boundary shape')])],
  '0.1 to 0.8 in number order works well. Do 0.4 Gradient descent before 0.8 Feature scaling, and 0.5 before 0.6.', HERO0)

M3 = page('Neural Networks Lab', 'AI Playground · Module 3 of 12', 'Neural networks',
  'Seven hands-on labs that build a neural network from a single neuron up to deep stacks, then open it up: watch values flow forward, errors flow back, and the boundary take shape epoch by epoch.',
  [('Choose the feature space', 'Pick a shape: blobs, XOR corners, a circle in a ring, two moons, a spiral, or noisy labels.'),
   ('Set the parameters', 'Layers, neurons, activation, learning rate, optimiser, batch size, L2, dropout, initialisation and more.'),
   ('Train and test', 'Train in your browser, replay the training, and check accuracy on held-out points.')],
  [('From one neuron to a network', 'What a neuron computes, and why stacking them with a bend makes them powerful.', [
     ('perceptron', '3.1', 'Core', 'Perceptron', 'One neuron that learns from its mistakes. Replay it, and watch it fail on XOR.', 'inputs, learning rate, epochs'),
     ('activations', '3.2', 'Core', 'Activation functions', 'Sigmoid, tanh, ReLU and friends, with their slopes, and what each does to the boundary.', 'activation, neurons, learning rate'),
     ('mlp', '3.3', 'Core', 'Multi-layer perceptron', 'Build a network, train it and replay the boundary forming. See every weight in the diagram.', 'inputs, layers, neurons, batch size')]),
   ('How networks learn', 'The machinery under the hood of every modern model.', [
     ('backprop', '3.4', 'Plus', 'Backpropagation', 'Follow one point forward to a prediction and backward as gradients, with every number shown.', 'hidden neurons, point, direction'),
     ('optimizers', '3.5', 'Plus', 'Optimisers', 'SGD, Momentum, RMSprop and Adam race from the same start.', 'learning rate, epochs, batch size')]),
   ('Making networks work well', 'Fighting overfitting, and keeping deep networks trainable.', [
     ('regularisation', '3.6', 'Plus', 'Regularisation', 'L2, dropout and early stopping against a network that memorises noisy labels.', 'L2, dropout, early stopping'),
     ('deep-networks', '3.7', 'Stretch', 'Deep networks', 'Vanishing gradients, good initialisation and layer normalisation, layer by layer.', 'depth, activation, init, layer norm')])],
  '3.1 to 3.7. Module 0 (loss and gradient descent) helps before 3.4 Backpropagation.', HERO3)

open('/home/user/module0/index.html', 'w').write(M0)
open('/home/user/module3/index.html', 'w').write(M3)
print('ok')
