PAGES = []

PAGES.append(dict(
id='perceptron', num='3.1', level='Core', task='The first neuron', name='Perceptron', short='Perceptron',
lead='The perceptron is one artificial neuron: it adds up weighted inputs and says yes if the total is above zero. It learns by nudging its weights every time it makes a mistake.',
how=[
 'Score = w₁·x₁ + w₂·x₂ + b. If the score is above 0 the answer is B, otherwise A. The line where the score is exactly 0 is the boundary.',
 'Go through the training points one by one. When a point is on the wrong side, move the weights a little towards it: w ← w + rate · (correct answer) · x.',
 'One pass through all the points is an epoch. If the classes can be split by a straight line, the mistakes eventually drop to zero.',
 'If they cannot, it never settles. That limit is why we stack neurons into networks (next labs).'],
tries=[
 'Two blobs: drag the replay slider from 0 and watch the line swing into place. Mistakes reach zero.',
 'XOR corners: no straight line works, so mistakes never stop. Now switch features to "with squares and product". It can work now.',
 'Circle in a ring with squared features: the boundary becomes a circle, made by the same single neuron.',
 'Set the learning rate very low or very high on blobs. Does it change where the line ends up? (For a perceptron, much less than you would think.)'],
script=r'''
const FE = { raw: x=>[x[0], x[1]], sq: x=>[x[0], x[1], x[0]*x[0], x[1]*x[1], x[0]*x[1]] };
Lab.page({ id:'perceptron', datasets:['blobs','xor','circles','moons'], defaults:{ dataset:'blobs', n:160, noise:0.25 },
  params:[
    { id:'feat', label:'Inputs to the neuron', type:'select', value:'raw', options:[['raw','x₁, x₂ (straight line)'],['sq','with squares and product (x₁², x₂², x₁x₂)']] },
    { id:'lr', label:'Learning rate', type:'range', min:-2, max:0.5, step:0.1, value:-1, log:true },
    { id:'epochs', label:'Epochs (passes through the data)', type:'range', min:1, max:60, step:1, value:25 },
    { id:'frame', label:'Replay: show epoch', type:'range', min:0, max:100, step:1, value:100, live:true, show:v=>v+'%' }
  ],
  train(X, y, p, c){
    const f = FE[p.feat], F = X.map(f), d = F[0].length; let w = new Array(d).fill(0), b = 0;
    const hist = [{ w: w.slice(), b }], mist = [], acc = [];
    for (let e = 1; e <= p.epochs; e++) {
      let m = 0; Lab.shuffle([...F.keys()], c.rng).forEach(i=>{ const t = y[i] ? 1 : -1, s = Lab.dot(w, F[i]) + b; if (t*s <= 0) { m++; w = w.map((v,j)=>v + p.lr*t*F[i][j]); b += p.lr*t; } });
      mist.push(m); hist.push({ w: w.slice(), b });
      acc.push(c.Xte.filter((x,i)=>((Lab.dot(w, f(x))+b) > 0 ? 1 : 0) === c.yte[i]).length / c.Xte.length);
    }
    const cur = { k: hist.length-1 }, sc = x=>{ const h = hist[cur.k]; return Lab.dot(h.w, f(x)) + h.b; };
    const names = p.feat === 'raw' ? ['x₁','x₂'] : ['x₁','x₂','x₁²','x₂²','x₁x₂'];
    return {
      view(pp){ cur.k = Math.round(pp.frame/100*(hist.length-1)); },
      score: sc,
      proba(x){ const s = 1/(1+Math.exp(-4*sc(x))); return [1-s, s]; },
      predict(x){ return sc(x) > 0 ? 1 : 0; },
      overlay(ctx, plot, col){ Lab.contour(ctx, plot, sc, 0, { color: col.ink, width: 2.2 }); },
      info(){ const h = hist[cur.k], m = cur.k ? mist[cur.k-1] : '–';
        return `<h3>The neuron after epoch ${cur.k} of ${hist.length-1}</h3><p style="font:13px var(--f-mono)">score = ${h.w.map((v,j)=>`${Lab.fmt(v,2)}·${names[j]}`).join(' + ').replace(/\+ -/g,'− ')} ${h.b<0?'−':'+'} ${Lab.fmt(Math.abs(h.b),2)}</p><p>Mistakes during this epoch: <b>${m}</b> of ${F.length} training points. ${mist[mist.length-1]===0 ? 'The last epoch had no mistakes, so learning stopped changing anything.' : 'It still makes mistakes at the end, so the weights keep moving.'}</p>`; },
      get charts(){ return [{ title:'Mistakes per epoch', series:[{ label:'mistakes', values: mist, color:'c1' }], marker: Math.max(0, cur.k-1), xlabel:'epoch', yMin:0, note:'Each mistake moves the weights. Zero mistakes means the line separates the training points perfectly.' },
        { title:'Test accuracy per epoch', series:[{ label:'test', values: acc, color:'accent' }], marker: Math.max(0, cur.k-1), xlabel:'epoch', yMin:0, yMax:1 }]; }
    };
  }
});'''))

PAGES.append(dict(
id='activations', num='3.2', level='Core', task='Neurons', name='Activation functions', short='Activation functions',
lead='Between layers, every neuron passes its score through a bend called an activation function. Without the bend, a deep network can only draw straight lines.',
how=[
 'A hidden neuron computes z = w·inputs + b, then outputs f(z). The chart on the right shows f and its slope f′.',
 'Training needs the slope: the error signal flowing back through a neuron is multiplied by f′(z).',
 'Sigmoid and tanh flatten out for big z, so their slope goes to almost 0. ReLU has slope 1 for every positive z.',
 'Linear (no bend) collapses the whole network into one straight-line model. Step has slope 0 everywhere, so nothing can learn.'],
tries=[
 'On Circle in a ring, choose Linear. Even with two hidden layers the boundary stays straight.',
 'Choose Step. Training accuracy is stuck: no slope, no learning signal.',
 'Compare ReLU and tanh on the Spiral. ReLU boundaries are made of straight pieces; tanh boundaries are smooth.',
 'Look at the slope curve: where is it zero or tiny? That is where neurons stop learning.'],
script=r'''
Lab.page({ id:'activations', datasets:['circles','moons','xor','spiral'], defaults:{ dataset:'circles', n:240, noise:0.2 },
  params:[
    { id:'act', label:'Activation function', type:'select', value:'tanh', options: Lab.actOptions(['sigmoid','tanh','relu','leaky','linear','step']) },
    { id:'width', label:'Neurons per hidden layer (2 layers)', type:'range', min:2, max:16, step:1, value:8 },
    { id:'lr', label:'Learning rate', type:'range', min:-3, max:0, step:0.1, value:-1.5, log:true },
    { id:'epochs', label:'Epochs', type:'range', min:10, max:300, step:10, value:120 }
  ],
  train(X, y, p, c){
    const res = Lab.trainNet(X, y, c.K, { hidden:[p.width, p.width], act:p.act, init: p.act==='relu'||p.act==='leaky' ? 'he' : 'xavier', lr:p.lr, epochs:p.epochs, batch:16, opt:'adam', rng:c.rng, Xte:c.Xte, yte:c.yte });
    const A = Lab.ACTS[p.act], pts = n=>[...Array(161).keys()].map(i=>{ const z = -4 + i/20; return [z, n ? A.d(z) : A.f(z)]; });
    let dead = 0, tot = 0; if (p.act === 'relu') X.slice(0, 80).forEach(x=>{ const c2 = Lab.forward(res.net, x); c2.zn.forEach(l=>l.forEach(v=>{ tot++; if (v <= 0) dead++; })); });
    return Lab.nnModel(res, {
      info: () => `<h3>${Lab.ACT_LABELS[p.act]}</h3><p>${({ sigmoid:'Squashes any score into 0 to 1. Its slope is at most 0.25, and almost 0 for big scores.', tanh:'Squashes into −1 to 1, centred on 0. Slope up to 1, but flat for big scores.', relu:'Keeps positive scores, zeroes negative ones. Slope 1 or 0. Fast and simple: the most common choice.', leaky:'Like ReLU, but negative scores keep a small slope (0.1), so neurons never go completely silent.', linear:'No bend at all. Stacking linear layers is still just one linear function.', step:'Jumps from 0 to 1. Its slope is 0 everywhere, so gradient descent gets no signal.' })[p.act]}</p>${p.act==='relu' ? `<p>${Math.round(100*dead/Math.max(1,tot))}% of hidden-neuron outputs are exactly 0 for these inputs.</p>` : ''}`,
      charts: [{ xy:true, title:'The function f(z) and its slope f′(z)', xr:[-4,4], yr:[-1.5,1.5], zero:true, xlabel:'z (neuron score)', series:[{ points: pts(0), color:'accent', width:2.6 }, { points: pts(1), color:'c1', dash:[5,4] }], note:'<span class="cls" style="background:var(--accent)"></span>f(z) <span class="cls" style="background:var(--c1);margin-left:10px"></span>slope f′(z), dashed' }].concat(Lab.lossCharts(res))
    });
  }
});'''))

PAGES.append(dict(
id='mlp', num='3.3', level='Core', task='Networks', name='Multi-layer perceptron', short='Multi-layer perceptron',
lead='Stack layers of neurons and the network can bend its boundary into almost any shape. Build one, train it, and replay how the boundary forms.',
how=[
 'Inputs go in on the left. Each hidden layer mixes the previous layer\'s outputs with its own weights, then applies the activation.',
 'The output layer gives a score per class, turned into probabilities with softmax.',
 'Training repeats: take a small batch of points, measure the loss (how wrong the probabilities are), and move every weight a little downhill (backpropagation, lab 3.4).',
 'The diagram shows the weights: blue lines are positive, orange negative, and thicker means bigger.'],
tries=[
 'Spiral with 1 layer of 4 neurons: it cannot fit. Add layers and neurons until it can.',
 'Replay the training with the slider. The boundary starts nearly flat and slowly curls.',
 'Feed in extra features (squares, or sines) and see how a tiny network suddenly copes with circles or spirals.',
 'Make the batch size 1 and then 64. Smaller batches give noisier but more frequent updates.'],
script=r'''
Lab.page({ id:'mlp', datasets:['spiral','circles','moons','xor','three'], defaults:{ dataset:'spiral', n:260, noise:0.15 },
  params:[
    { id:'features', label:'Inputs', type:'select', value:'xy', options: Object.keys(Lab.FEATURES).map(k=>[k, Lab.FEATURES[k].label]) },
    { id:'layers', label:'Hidden layers', type:'range', min:1, max:4, step:1, value:2 },
    { id:'width', label:'Neurons per hidden layer', type:'range', min:2, max:16, step:1, value:12 },
    { id:'act', label:'Activation', type:'select', value:'tanh', options: Lab.actOptions(['tanh','relu','sigmoid','leaky']) },
    { id:'lr', label:'Learning rate (Adam)', type:'range', min:-3, max:-0.5, step:0.1, value:-1.5, log:true },
    { id:'batch', label:'Batch size', type:'select', value:'16', options:[['1','1'],['4','4'],['16','16'],['64','64']] },
    { id:'epochs', label:'Epochs', type:'range', min:10, max:400, step:10, value:300 },
    { id:'frame', label:'Replay: show training at', type:'range', min:0, max:100, step:1, value:100, live:true, show:v=>v+'%' }
  ],
  train(X, y, p, c){
    const res = Lab.trainNet(X, y, c.K, { hidden: Array(p.layers).fill(p.width), act:p.act, init: p.act==='relu'||p.act==='leaky' ? 'he' : 'xavier', lr:p.lr, epochs:p.epochs, batch:+p.batch, opt:'adam', features:p.features, rng:c.rng, Xte:c.Xte, yte:c.yte });
    const nW = res.net.W.reduce((s,m)=>s + m.length*m[0].length, 0) + res.net.b.reduce((s,v)=>s+v.length, 0);
    let snap = { epoch: res.hist.tr.length, net: res.net };
    const m = Lab.nnModel(res, {
      view(pp){ snap = Lab.snapAt(res, pp.frame); m.cur.net = snap.net; },
      info: () => { const e = snap.epoch, h = res.hist; return `<h3>Network at epoch ${e} of ${h.tr.length}</h3><p>${res.sizes.join(' → ')} neurons, <b>${nW}</b> weights and biases to learn.${e ? ` Training loss ${Lab.fmt(h.tr[e-1],3)}, test accuracy ${Math.round(h.teAcc[e-1]*100)}%.` : ' Before any training the weights are random.'}</p><canvas class="netcv" id="netcv" aria-label="Network diagram"></canvas>`; },
      afterInfo(el){ const cv = el.querySelector('#netcv'); if (cv) Lab.drawNet(cv, snap.net, { inNames: Lab.FEATURES[p.features].names, radius: res.sizes.some(s=>s>10) ? 6 : 9 }); },
      get charts(){ return Lab.lossCharts(res, Math.max(0, snap.epoch-1)); }
    });
    return m;
  }
});'''))

PAGES.append(dict(
id='backprop', num='3.4', level='Plus', task='How networks learn', name='Backpropagation', short='Backpropagation',
lead='Pick one training point and follow it through a small network: forward to a prediction, then backward as an error signal that tells every weight which way to move.',
how=[
 'Forward pass: each hidden neuron computes z = Σ w·a + b and outputs a = f(z). The outputs become probabilities with softmax.',
 'Loss for this point: −log(probability of the correct class). Small when the network is confident and right.',
 'Backward pass: at the output the error is δ = p − y (probability minus the correct answer, 1 or 0). Each hidden neuron receives δ = (Σ weight · δ from the layer above) × f′(z).',
 'Each weight\'s gradient is (δ of the neuron it feeds) × (activation coming in). Gradient descent subtracts learning rate × gradient.'],
tries=[
 'Set the replay to 0%: the network is untrained, the probabilities are near 50/50 and the errors are big.',
 'At 100%, pick a point the network gets right. The deltas and gradients are tiny: nothing left to learn from it.',
 'Find a misclassified point (marked with a red ring). Its gradients are the biggest.',
 'Switch between Forward and Backward to see values flow right, then errors flow left.'],
script=r'''
Lab.page({ id:'backprop', datasets:['xor','moons','circles','blobs'], defaults:{ dataset:'xor', n:120, noise:0.2 },
  params:[
    { id:'hid', label:'Hidden neurons (one layer)', type:'range', min:2, max:4, step:1, value:3 },
    { id:'act', label:'Activation', type:'select', value:'tanh', options: Lab.actOptions(['tanh','sigmoid','relu']) },
    { id:'lr', label:'Learning rate (Adam)', type:'range', min:-2.5, max:-0.5, step:0.1, value:-1.3, log:true },
    { id:'epochs', label:'Epochs', type:'range', min:10, max:300, step:10, value:150 },
    { id:'frame', label:'Replay: weights at', type:'range', min:0, max:100, step:1, value:100, live:true, show:v=>v+'%' },
    { id:'idx', label:'Training point to follow', type:'range', min:1, max:84, step:1, value:1, live:true },
    { id:'dir', label:'Show', type:'select', value:'fwd', live:true, options:[['fwd','Forward pass: values'],['bwd','Backward pass: errors and gradients']] }
  ],
  train(X, y, p, c){
    const res = Lab.trainNet(X, y, c.K, { hidden:[p.hid], act:p.act, init:'xavier', lr:p.lr, epochs:p.epochs, batch:8, opt:'adam', rng:c.rng, Xte:c.Xte, yte:c.yte });
    let snap = { epoch: res.hist.tr.length, net: res.net }, pp0 = p;
    const pick = () => Math.min(X.length, Math.max(1, pp0.idx)) - 1;
    const f2 = v=>Lab.fmt(v, 2), A = Lab.ACTS[p.act];
    const m = Lab.nnModel(res, {
      view(pp){ pp0 = pp; snap = Lab.snapAt(res, pp.frame); m.cur.net = snap.net; },
      overlayTop(ctx, plot, col){ const x = X[pick()]; ctx.save(); ctx.strokeStyle = col.ink; ctx.lineWidth = 2.5; ctx.beginPath(); ctx.arc(plot.sx(x[0]), plot.sy(x[1]), 11, 0, 7); ctx.stroke(); ctx.beginPath(); ctx.moveTo(plot.sx(x[0])+11, plot.sy(x[1])-11); ctx.lineTo(plot.sx(x[0])+24, plot.sy(x[1])-24); ctx.stroke(); ctx.fillStyle = col.ink; ctx.font = '600 12px "IBM Plex Sans", sans-serif'; ctx.fillText('this point', plot.sx(x[0])+26, plot.sy(x[1])-26); ctx.restore(); },
      info(){
        const i = pick(), x = X[i], yi = y[i], net = snap.net, cc = Lab.forward(net, x), g = Lab.backward(net, cc, yi), hz = cc.z[0], ha = cc.a[1], p2 = cc.p, W1 = net.W[0], W2 = net.W[1];
        m._g = { cc, g, net }; const N = Lab.CLASS_NAMES;
        const fwd = `<ol class="steps-list"><li>input x = (${f2(x[0])}, ${f2(x[1])}), correct class ${N[yi]}</li><li>hidden 1: z = ${f2(W1[0][0])}·${f2(x[0])} + ${f2(W1[0][1])}·${f2(x[1])} + ${f2(net.b[0][0])} = ${f2(hz[0])}, a = f(z) = ${f2(ha[0])}</li>${ha.slice(1).map((v,j)=>`<li>hidden ${j+2}: z = ${f2(hz[j+1])}, a = ${f2(v)}</li>`).join('')}<li>output scores: ${cc.out.map(f2).join(', ')} → softmax → P(A) = ${f2(p2[0])}, P(B) = ${f2(p2[1])}</li><li>loss = −log P(${N[yi]}) = <b>${f2(-Math.log(p2[yi]+1e-12))}</b></li></ol>`;
        const d1 = g.deltas[0], d2 = g.deltas[1];
        const bwd = `<ol class="steps-list"><li>output errors δ = p − y = (${d2.map(f2).join(', ')})</li><li>hidden 1: δ = (${W2[0][0] < 0 ? '(' + f2(W2[0][0]) + ')' : f2(W2[0][0])}·${f2(d2[0])} + ${W2[1][0] < 0 ? '(' + f2(W2[1][0]) + ')' : f2(W2[1][0])}·${f2(d2[1])}) × f′(${f2(hz[0])}) = ${f2(d1[0])}</li>${d1.slice(1).map((v,j)=>`<li>hidden ${j+2}: δ = ${f2(v)}</li>`).join('')}<li>gradient of weight x₁ → hidden 1 = δ × input = ${f2(d1[0])} × ${f2(x[0])} = <b>${f2(g.gW[0][0][0])}</b></li><li>update: ${f2(W1[0][0])} − learning rate × ${f2(g.gW[0][0][0])}. Bigger errors give bigger moves.</li></ol>`;
        return `<h3>Point ${i+1}: ${pp0.dir==='fwd' ? 'forward pass' : 'backward pass'} (weights at epoch ${snap.epoch})</h3>${pp0.dir==='fwd' ? fwd : bwd}<canvas class="netcv tall" id="netcv" aria-label="Network diagram with values"></canvas><p>${pp0.dir==='fwd' ? 'Labels on neurons are their outputs; labels on lines are the weights.' : 'Labels on neurons are their errors δ; labels on lines are the weight gradients.'}</p>`;
      },
      afterInfo(el){ const cv = el.querySelector('#netcv'); if (!cv || !m._g) return; const { cc, g, net } = m._g, fw = pp0.dir==='fwd';
        Lab.drawNet(cv, net, { padX: 70, inNames: ['x₁','x₂'], nodeText:(l,i)=> fw ? (l===0 ? f2(cc.a[0][i]) : l===1 ? f2(cc.a[1][i]) : 'P=' + f2(cc.p[i])) : (l===0 ? '' : 'δ ' + f2(g.deltas[l-1][i])), edgeText:(l,i,j)=> fw ? f2(net.W[l][i][j]) : f2(g.gW[l][i][j]) }); },
      get charts(){ return Lab.lossCharts(res, Math.max(0, snap.epoch-1)).slice(0,1); }
    });
    return m;
  }
});'''))
