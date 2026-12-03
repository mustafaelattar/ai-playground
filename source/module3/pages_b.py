PAGES = []

PAGES.append(dict(
id='optimizers', num='3.5', level='Plus', task='Training', name='Optimisers: SGD, Momentum, RMSprop, Adam', short='Optimisers',
lead='Four ways to walk downhill. All four start from exactly the same random network and see the same batches; only the rule for taking a step differs.',
how=[
 'SGD: step = learning rate × gradient. Simple, but slow in flat directions and jumpy in steep ones.',
 'Momentum: keep a running velocity, like a ball rolling downhill. It speeds up along a consistent slope and smooths out the jitter.',
 'RMSprop: divide each weight\'s step by the recent size of its gradients, so every weight moves at a similar pace.',
 'Adam: momentum and RMSprop together. It is the usual default for training networks.'],
tries=[
 'Look at the loss curves. Which optimiser gets lowest fastest?',
 'Lower the learning rate a lot. SGD nearly stops; Adam and RMSprop still move, because they rescale their steps.',
 'Raise the learning rate to the top. Which ones become unstable?',
 'Use "Show the boundary of" to compare what each network has learned after the same number of epochs.'],
script=r'''
const OPT = [['sgd','SGD','c0'],['momentum','Momentum','c1'],['rmsprop','RMSprop','c2'],['adam','Adam','accent']];
Lab.page({ id:'optimizers', datasets:['spiral','moons','circles','xor'], defaults:{ dataset:'moons', n:200, noise:0.2 },
  params:[
    { id:'lr', label:'Learning rate (SGD, Momentum)', type:'range', min:-3, max:0, step:0.1, value:-1, log:true },
    { id:'epochs', label:'Epochs', type:'range', min:10, max:200, step:10, value:80 },
    { id:'batch', label:'Batch size', type:'select', value:'16', options:[['4','4'],['16','16'],['64','64']] },
    { id:'show', label:'Show the boundary of', type:'select', value:'adam', live:true, options: OPT.map(o=>[o[0], o[1]]) }
  ],
  train(X, y, p, c){
    const seed = Math.floor(c.rng()*1e9), R = {};
    OPT.forEach(([k])=>{ R[k] = Lab.trainNet(X, y, c.K, { hidden:[8,8], act:'tanh', init:'xavier', lr: k==='rmsprop'||k==='adam' ? p.lr/10 : p.lr, epochs:p.epochs, batch:+p.batch, opt:k, rng:Lab.rng(seed), Xte:c.Xte, yte:c.yte }); });
    const cur = { k: p.show }, net = () => R[cur.k].net;
    const reach = h => { const i = h.findIndex(v=>v < 0.3); return i < 0 ? 'never' : String(i+1); };
    return {
      view(pp){ cur.k = pp.show; },
      proba: x => Lab.predictNet(net(), x),
      predict: x => Lab.argmax(Lab.predictNet(net(), x)),
      info: () => `<h3>After ${p.epochs} epochs</h3><div class="scroll"><table class="cm"><tr><th>optimiser</th><th>step size</th><th>training loss</th><th>test accuracy</th><th>epochs to loss &lt; 0.3</th></tr>${OPT.map(([k,n,col])=>{ const h = R[k].hist, L = h.tr.length-1; return `<tr${k===cur.k?' style="font-weight:600"':''}><th><span class="cls" style="background:var(--${col==='accent'?'accent':col})"></span>${n}</th><td>${Lab.fmt(k==='rmsprop'||k==='adam' ? p.lr/10 : p.lr,3)}</td><td>${isFinite(h.tr[L]) ? Lab.fmt(h.tr[L],3) : 'blew up'}</td><td>${Math.round(h.teAcc[L]*100)}%</td><td>${reach(h.tr)}</td></tr>`; }).join('')}</table></div><p>RMSprop and Adam use one tenth of the learning rate, because they rescale their own steps. The plot shows the boundary of <b>${OPT.find(o=>o[0]===cur.k)[1]}</b>.</p>`,
      charts:[{ title:'Training loss: all four optimisers', series: OPT.map(([k,n,col])=>({ label:n, values:R[k].hist.tr, color:col })), xlabel:'epoch', yMin:0, yMax: Math.max(1, R.sgd.hist.tr[0]*1.1), note: OPT.map(([k,n,col],i)=>`<span class="cls" style="background:var(--${col})${i?';margin-left:10px':''}"></span>${n}`).join(' ') }]
    };
  }
});'''))

PAGES.append(dict(
id='regularisation', num='3.6', level='Plus', task='Generalisation', name='Regularisation: L2, dropout, early stopping', short='Regularisation',
lead='A big network on a small, noisy dataset will memorise the noise. Three classic tricks keep it honest: penalise big weights, randomly switch neurons off, or stop training at the right moment.',
how=[
 'L2 (weight decay): add a penalty for large weights, so the network prefers smoother boundaries.',
 'Dropout: during training each hidden neuron is switched off at random, so no single neuron can memorise a point. At test time all neurons are used.',
 'Early stopping: hold back some training points as a validation set and keep the network from the epoch where validation loss was lowest.',
 'Watch the gap between training loss (falls forever) and test loss (rises again once the network overfits).'],
tries=[
 'With everything off, train on the moons with wrong labels. The boundary wraps around single noisy points and test loss climbs.',
 'Turn on L2 step by step. The boundary smooths out. Too much and it underfits.',
 'Try dropout 0.3 instead. Training loss becomes noisy but test accuracy improves.',
 'Turn on early stopping and look at where the dashed line lands on the loss chart.'],
script=r'''
const flip = (base, label) => ({ label, k:2, gen(n, s, r){ const d = Lab.CLASS_SETS[base].gen(n, s, r); d.y = d.y.map(v => r() < 0.15 ? 1-v : v); return d; } });
Lab.CLASS_SETS.moonsflip = flip('moons', 'Moons, 15% wrong labels'); Lab.CLASS_SETS.circlesflip = flip('circles', 'Ring, 15% wrong labels');
Lab.page({ id:'regularisation', datasets:['moonsflip','circlesflip','moons','spiral'], defaults:{ dataset:'moonsflip', n:100, noise:0.3 },
  params:[
    { id:'l2', label:'L2 penalty', type:'range', min:-5, max:-0.5, step:0.25, value:-5, log:true, show:v=>v<2e-5?'none':Lab.fmt(v,4) },
    { id:'drop', label:'Dropout (share of hidden neurons switched off)', type:'range', min:0, max:0.6, step:0.05, value:0, show:v=>Math.round(v*100)+'%' },
    { id:'early', label:'Early stopping (uses 25% of training points for validation)', type:'check', value:false },
    { id:'patience', label:'Patience: epochs without improvement before stopping', type:'range', min:5, max:80, step:5, value:30, when:p=>p.early },
    { id:'epochs', label:'Epochs', type:'range', min:50, max:500, step:25, value:300 },
    { id:'width', label:'Neurons per hidden layer (2 layers)', type:'range', min:8, max:40, step:4, value:32 }
  ],
  train(X, y, p, c){
    let Xt = X, yt = y, Xv = [], yv = [];
    if (p.early) { const idx = Lab.shuffle([...X.keys()], c.rng), nv = Math.max(4, Math.round(X.length*0.25)); Xv = idx.slice(0,nv).map(i=>X[i]); yv = idx.slice(0,nv).map(i=>y[i]); Xt = idx.slice(nv).map(i=>X[i]); yt = idx.slice(nv).map(i=>y[i]); }
    const res = Lab.trainNet(Xt, yt, c.K, { hidden:[p.width, p.width], act:'relu', init:'he', lr:0.01, epochs:p.epochs, batch:8, opt:'adam', l2: p.l2 < 2e-5 ? 0 : p.l2, dropout:p.drop, rng:c.rng, Xte:c.Xte, yte:c.yte, Xva:Xv, yva:yv, patience: p.early ? p.patience : 0 });
    const h = res.hist, wsq = res.net.W.reduce((s,m)=>s + m.reduce((t,r)=>t + r.reduce((u,v)=>u+v*v,0),0),0);
    const best = p.early ? res.bestEpoch : h.tr.length, minTe = h.te.indexOf(Math.min(...h.te)) + 1;
    const series = [{ label:'training', values:h.tr, color:'c0' }, { label:'test', values:h.te, color:'c1' }].concat(p.early ? [{ label:'validation', values:h.va, color:'accent' }] : []);
    return Lab.nnModel(res, {
      info: () => `<h3>What happened</h3><div class="kv"><span>epochs run</span><span>${h.tr.length}${res.stoppedAt ? ' (stopped early)' : ''}</span><span>network kept from epoch</span><span>${best}</span><span>trained on</span><span>${Xt.length} points${p.early ? `, ${Xv.length} held for validation` : ''}</span><span>size of the weights (Σw²)</span><span>${Lab.fmt(wsq,1)}</span><span>test loss was lowest at epoch</span><span>${minTe}</span></div>`,
      charts:[{ title:'Loss while training', series, marker: best-1, xlabel:'epoch', yMin:0, yMax: Math.max(1.2, h.tr[0]*1.3), note:'<span class="cls" style="background:var(--c0)"></span>training <span class="cls" style="background:var(--c1);margin-left:10px"></span>test' + (p.early ? ' <span class="cls" style="background:var(--accent);margin-left:10px"></span>validation' : '') + '. The dashed line marks the network that is kept.' },
        { title:'Accuracy while training', series:[{ label:'training', values:h.trAcc, color:'c0' }, { label:'test', values:h.teAcc, color:'c1' }], marker: best-1, xlabel:'epoch', yMin:0.4, yMax:1 }]
    });
  }
});'''))

PAGES.append(dict(
id='deep-networks', num='3.7', level='Stretch', task='Going deep', name='Deep networks: vanishing gradients, initialisation, normalisation', short='Deep networks',
lead='Stack many layers and the learning signal can fade to nothing (or explode) before it reaches the first layers. Good starting weights and normalisation keep it alive.',
how=[
 'The error signal travels backwards through every layer, multiplied each time by weights and by the activation\'s slope.',
 'Sigmoid\'s slope is at most 0.25, so after 8 layers the signal can be 0.25⁸ ≈ 0.00002 of its size: early layers barely learn.',
 'Initialisation sets the starting weight size. Xavier (for tanh) and He (for ReLU) are chosen so signals keep roughly the same size from layer to layer.',
 'Layer normalisation rescales each layer\'s scores to mean 0 and spread 1, which keeps signals in a healthy range at any depth.'],
tries=[
 'Depth 8 with sigmoid: the gradient chart drops off a cliff towards layer 1 (about a million times smaller) and the network does not learn.',
 'Same depth, ReLU with He init. The line becomes nearly flat, so every layer gets a useful signal, and training works.',
 'Tanh with "small" init: the signal shrinks layer by layer until nothing reaches the start. Xavier fixes it.',
 'Tanh with "large" init: neurons get stuck at ±1 and training stalls. Now turn on layer normalisation: it rescues training.'],
script=r'''
Lab.page({ id:'deep-networks', datasets:['circles','moons','spiral','xor'], defaults:{ dataset:'circles', n:200, noise:0.15 },
  params:[
    { id:'depth', label:'Hidden layers', type:'range', min:1, max:10, step:1, value:8 },
    { id:'act', label:'Activation', type:'select', value:'sigmoid', options: Lab.actOptions(['sigmoid','tanh','relu']) },
    { id:'init', label:'Starting weights', type:'select', value:'xavier', options:[['small','Small (sd 0.01)'],['xavier','Xavier (for tanh)'],['he','He (for ReLU)'],['large','Large (sd 2)']] },
    { id:'ln', label:'Layer normalisation', type:'check', value:false },
    { id:'lr', label:'Learning rate (SGD with momentum)', type:'range', min:-3, max:-0.5, step:0.1, value:-2, log:true },
    { id:'epochs', label:'Epochs', type:'range', min:10, max:150, step:10, value:60 }
  ],
  train(X, y, p, c){
    const res = Lab.trainNet(X, y, c.K, { hidden: Array(p.depth).fill(8), act:p.act, init:p.init, ln:p.ln, lr:p.lr, epochs:p.epochs, batch:16, opt:'momentum', rng:c.rng, Xte:c.Xte, yte:c.yte });
    const G = res.hist.grad, L = G[0].length, lg = v=>Math.log10(Math.max(v, 1e-12));
    const first = G[0].map(lg), last = G[G.length-1].map(lg), lo = Math.floor(Math.min(...first, ...last)), hi = Math.ceil(Math.max(...first, ...last));
    const ratio = G[0][0] / Math.max(1e-30, G[0][L-1]);
    return Lab.nnModel(res, {
      info: () => `<h3>Signal strength through ${p.depth} hidden layers</h3><p>In the first epoch, the gradient reaching layer 1 was <b>${ratio < 1 ? '1/' + Lab.fmt(1/ratio, 2) : Lab.fmt(ratio, 2) + '×'}</b> the size of the gradient at the output layer. ${ratio < 1e-3 ? 'That is a vanishing gradient: the first layers hardly learn.' : ratio > 1e3 ? 'That is an exploding gradient: steps can become wild.' : 'That is a healthy range: every layer can learn.'}</p><p>Final training loss ${Lab.fmt(res.hist.tr[res.hist.tr.length-1],3)}, test accuracy ${Math.round(res.hist.teAcc[res.hist.teAcc.length-1]*100)}%.</p>`,
      charts:[{ xy:true, title:'Gradient size per layer (log₁₀ scale)', xr:[1, L], yr:[lo, hi === lo ? lo+1 : hi], xlabel:'layer (1 = first, right = output)', ylabel:'log₁₀ gradient size', series:[{ points:first.map((v,i)=>[i+1,v]), color:'c1' }, { points:last.map((v,i)=>[i+1,v]), color:'c0', dash:[5,4] }], dots: first.map((v,i)=>({ x:i+1, y:v, color:'c1' })), note:'<span class="cls" style="background:var(--c1)"></span>first epoch <span class="cls" style="background:var(--c0);margin-left:10px"></span>last epoch (dashed). Each step down by 1 means ten times smaller.' }].concat(Lab.lossCharts(res).slice(0,1))
    });
  }
});'''))
