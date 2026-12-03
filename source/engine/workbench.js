  /* ---------- one-screen workbench: shared by Lab.page and Lab.unsup ----------
     Each method family gets its own panel title, control groups, action name and data label.
     Lab.PROFILES[id] says which family a lab belongs to and how its parameters are grouped.
     Parameters listed under `view` move below the plot: they change the picture, not the model. */
  Lab.FAMILIES = {
    classifier: { tag: 'Classification', panel: 'Classifier settings', data: 'Labelled points', action: 'Train & test', scores: 'Accuracy' },
    regressor: { tag: 'Regression', panel: 'Regression settings', data: 'Points to fit', action: 'Fit & test', scores: 'Error' },
    clusterer: { tag: 'Clustering', panel: 'Clustering settings', data: 'Unlabelled points', action: 'Find clusters', scores: 'Cluster quality' },
    projector: { tag: 'Feature extraction', panel: 'Projection settings', data: 'High-dimensional data', action: 'Project the data', scores: 'Projection quality' },
    detector: { tag: 'Anomaly detection', panel: 'Detector settings', data: 'Points with hidden outliers', action: 'Score the points', scores: 'Detection' },
    rules: { tag: 'Association rules', panel: 'Rule mining settings', data: 'Shopping baskets', action: 'Mine rules', scores: 'Rules' },
    optimiser: { tag: 'Optimisation', panel: 'Optimiser settings', data: 'Points to fit', action: 'Run descent', scores: 'Result' },
    matcher: { tag: 'Data as vectors', panel: 'Matching settings', data: 'Data table', action: 'Match rows', scores: 'Matching' },
    network: { tag: 'Neural network', panel: 'Network settings', data: 'Labelled points', action: 'Train network', scores: 'Accuracy' }
  };
  Lab.PROFILES = {
    /* Module 0: foundations */
    'vectors': { family: 'matcher', groups: [['Plot axes', ['xf', 'yf']], ['How rows are compared', ['use', 'scale']], ['Inspect', ['row']]], action: 'Match test rows' },
    'distance': { family: 'classifier', panel: 'Similarity settings', groups: [['Similarity', ['metric']], ['Voting', ['k']]], action: 'Classify & test' },
    'loss': { family: 'regressor', panel: 'Loss settings', groups: [['Loss function', ['loss', 'delta']], ['Line to score', ['mode', 'w', 'b']]], action: 'Fit & score' },
    'gradient-descent': { family: 'optimiser', groups: [['Optimiser', ['method', 'lr', 'steps']], ['Starting point', ['w0', 'b0']]], view: ['frame'] },
    'cross-validation': { family: 'regressor', panel: 'Validation settings', groups: [['Model complexity', ['deg']], ['Validation', ['k']]], view: ['folds'], action: 'Cross-validate' },
    'bias-variance': { family: 'regressor', panel: 'Experiment settings', groups: [['Model complexity', ['deg', 'lam']], ['Experiment', ['R']]], action: 'Run experiment' },
    'metrics': { family: 'classifier', panel: 'Evaluation settings', groups: [['Decision threshold', ['thr']], ['Model', ['deg']]], action: 'Train & evaluate' },
    'feature-scaling': { family: 'optimiser', groups: [['Preprocessing', ['scale']], ['Optimiser', ['lr', 'steps']]], view: ['frame'] },
    /* Module 1: supervised */
    'linear-regression': { family: 'regressor', groups: [['Solver', ['method', 'lr', 'epochs']]], view: ['residuals'] },
    'polynomial-regression': { family: 'regressor', groups: [['Model complexity', ['deg']]] },
    'logistic-regression': { family: 'classifier', groups: [['Model', ['deg', 'l2']], ['Gradient descent', ['lr', 'epochs']]] },
    'knn': { family: 'classifier', groups: [['Neighbours', ['k', 'weight']], ['Distance', ['metric']]], action: 'Classify & test' },
    'naive-bayes': { family: 'classifier', groups: [['Probability model', ['smooth', 'priors']]], view: ['ellipses'] },
    'decision-tree': { family: 'classifier', groups: [['Tree growth', ['maxDepth', 'minLeaf']], ['Split rule', ['criterion']]], view: ['splits'], action: 'Grow tree & test' },
    'random-forest': { family: 'classifier', groups: [['Forest', ['trees', 'bootstrap', 'maxFeatures']], ['Each tree', ['maxDepth']]], view: ['single', 'which'], action: 'Grow forest & test' },
    'boosting': { family: 'classifier', groups: [['Ensemble', ['rounds', 'lr']], ['Weak learner', ['depth']]], view: ['halos'], action: 'Boost & test' },
    'linear-svm': { family: 'classifier', groups: [['Margin', ['C']], ['Optimisation', ['epochs']]], view: ['margins'] },
    'kernel-svm': { family: 'classifier', groups: [['Kernel', ['kernel', 'gamma', 'degree']], ['Margin', ['C']]], view: ['margins'] },
    'ridge-lasso': { family: 'regressor', groups: [['Regularisation', ['type', 'alpha']], ['Model complexity', ['deg']]], view: ['ghost'] },
    /* Module 2: unsupervised */
    'k-means': { family: 'clusterer', groups: [['Clusters', ['k', 'init']], ['Iterations', ['iters']]], view: ['trails'] },
    'hierarchical': { family: 'clusterer', groups: [['Merging rule', ['linkage']], ['Cut the tree', ['k']]], action: 'Build tree & cut' },
    'dbscan': { family: 'clusterer', groups: [['Density', ['eps', 'minPts']]] },
    'gmm': { family: 'clusterer', groups: [['Mixture', ['k', 'cov']], ['EM algorithm', ['iters']]], action: 'Fit mixture' },
    'pca': { family: 'projector', groups: [['Components', ['keep', 'scale']]], view: ['axes', 'recon'], action: 'Find components' },
    'tsne': { family: 'projector', groups: [['Neighbourhood', ['perp']], ['Optimisation', ['iters', 'lr', 'exag']]], view: ['frame'], action: 'Run t-SNE' },
    'isolation-forest': { family: 'detector', groups: [['Forest', ['trees', 'psi']], ['Flagging', ['share']]] },
    'apriori': { family: 'rules', groups: [['Thresholds', ['sup', 'conf', 'maxLen']], ['Ranking', ['sort']]] },
    /* Module 3: neural networks */
    'perceptron': { family: 'network', groups: [['Neuron', ['feat']], ['Training', ['lr', 'epochs']]], view: ['frame'], action: 'Train neuron' },
    'activations': { family: 'network', groups: [['Architecture', ['act', 'width']], ['Training', ['lr', 'epochs']]] },
    'mlp': { family: 'network', groups: [['Architecture', ['features', 'layers', 'width', 'act']], ['Training', ['lr', 'batch', 'epochs']]], view: ['frame'] },
    'backprop': { family: 'network', groups: [['Architecture', ['hid', 'act']], ['Training', ['lr', 'epochs']]], view: ['frame', 'idx', 'dir'] },
    'optimizers': { family: 'network', panel: 'Optimiser race', groups: [['Training', ['lr', 'epochs', 'batch']]], view: ['show'], action: 'Race the optimisers' },
    'deep-networks': { family: 'network', groups: [['Architecture', ['depth', 'act', 'init', 'ln']], ['Training', ['lr', 'epochs']]] },
    'regularisation': { family: 'network', groups: [['Architecture', ['width']], ['Regularisation', ['l2', 'drop', 'early', 'patience']], ['Training', ['epochs']]] }
  };

  Lab.workbench = function (cfg, fallbackFamily) {
    const prof = Lab.PROFILES[cfg.id] || {};
    const fam = Object.assign({}, Lab.FAMILIES[prof.family || fallbackFamily] || Lab.FAMILIES.classifier);
    if (prof.panel) fam.panel = prof.panel;
    fam.action = (prof.action || (cfg.trainLabel ? cfg.trainLabel.replace(/&amp;/g, '&') : fam.action));
    const viewIds = prof.view || [];
    document.body.classList.add('wb');
    const root = document.getElementById('lab');
    root.className = 'lab wb-grid';
    root.dataset.family = prof.family || fallbackFamily;

    /* header: title, lead, family tag, prev/next. The old header, intro and notes are folded in. */
    const top = document.querySelector('header.top'), intro = document.querySelector('.intro'), notes = document.querySelector('.notes'), pager = document.getElementById('pager');
    const backA = top && top.querySelector('a');
    const head = $('header', { class: 'wb-head' });
    const eyebrow = intro && intro.querySelector('.eyebrow'), h1 = intro && intro.querySelector('h1'), lead = intro && intro.querySelector('.lead');
    head.innerHTML = `<a class="wb-back" href="${backA ? backA.getAttribute('href') : 'index.html'}" title="${backA ? backA.textContent.replace(/^←\s*/, '') : 'Module overview'}">←<span> Overview</span></a>` +
      `<div class="wb-title"><p class="eyebrow">${eyebrow ? eyebrow.innerHTML : ''}<span class="wb-tag">${fam.tag}</span></p><h1>${h1 ? h1.innerHTML : ''}</h1></div>` +
      `<p class="wb-lead">${lead ? lead.innerHTML : ''}</p>`;
    if (pager) { pager.className = 'pager wb-pager'; head.appendChild(pager); }
    if (top) top.hidden = true;
    if (intro) intro.hidden = true;
    root.parentNode.insertBefore(head, root);
    if (notes) notes.remove();

    /* left: the method panel */
    const controls = $('div', { class: 'panel wb-controls' });
    controls.innerHTML = `<div class="wb-ph"><h2>${fam.panel}</h2></div>`;
    const groupsEl = $('div', { class: 'wb-groups' });
    controls.appendChild(groupsEl);
    const groups = {}, groupOf = {};
    (prof.groups || [['Parameters', (cfg.params || []).map((d) => d.id)]]).forEach(([title, ids]) => {
      const g = $('fieldset', { class: 'wb-group' }, `<legend>${title}</legend>`);
      groupsEl.appendChild(g); groups[title] = g; ids.forEach((id) => { groupOf[id] = g; });
    });
    const firstGroup = groupsEl.querySelector('.wb-group');
    const action = $('div', { class: 'wb-action' });
    controls.appendChild(action);

    /* middle: data strip, plot, view bar */
    const stage = $('div', { class: 'wb-stage' });
    const data = $('div', { class: 'panel wb-data' }, `<div class="wb-data-h"><span class="wb-k">${fam.data}</span><b class="wb-setname"></b></div>`);
    const dataRow = $('div', { class: 'wb-data-row' });
    data.appendChild(dataRow);
    const plotCard = $('div', { class: 'panel wb-plot' });
    const plotArea = $('div', { class: 'wb-plot-area' });
    const viewbar = $('div', { class: 'wb-viewbar' });
    const viewCtl = $('div', { class: 'wb-view' });
    plotCard.appendChild(plotArea); plotCard.appendChild(viewbar);
    stage.appendChild(data); stage.appendChild(plotCard);

    /* right: results with tabs */
    const results = $('div', { class: 'panel results wb-results' });
    root.appendChild(controls); root.appendChild(stage); root.appendChild(results);

    let activeTab = null;
    function tabify(rerender) {
      const panes = [];
      const scores = $('div', { class: 'rpane' }); scores.dataset.tab = fam.scores;
      const extra = results.querySelector('#extra');
      [...results.childNodes].forEach((n) => {
        if (n.nodeType === 1 && n.tagName === 'H3' && /^Results$/.test(n.textContent)) { n.remove(); return; }
        if (n.nodeType === 1 && extra && n.contains(extra)) {
          /* res-cols: keep any sibling boxes (confusion matrix) in the scores pane */
          [...n.children].forEach((c) => { if (c !== extra) scores.appendChild(c); });
          n.remove(); return;
        }
        scores.appendChild(n);
      });
      if (scores.textContent.trim() || scores.querySelector('canvas,table')) panes.push(scores);
      if (extra) {
        /* split "inside the model" content at each heading; consecutive charts share one tab */
        let cur = null;
        const kids = [...extra.childNodes];
        kids.forEach((n) => {
          const isH = n.nodeType === 1 && n.tagName === 'H3';
          if (isH) {
            const next = n.nextElementSibling, isChart = next && next.matches && next.matches('canvas.chart');
            if (isChart && cur && cur.dataset.charts) { cur.appendChild(n); return; }
            cur = $('div', { class: 'rpane' }); cur.dataset.tab = isChart ? 'Training curves' : n.textContent.replace(/\s*\(.*\)$/, '').slice(0, 26);
            if (isChart) cur.dataset.charts = '1';
            if (isChart && /accuracy|loss|error|while|over/i.test(n.textContent) === false) cur.dataset.tab = 'Charts';
            panes.push(cur);
          } else if (!cur) {
            if (n.nodeType === 1 || (n.textContent || '').trim()) { cur = $('div', { class: 'rpane' }); cur.dataset.tab = 'Details'; panes.push(cur); } else return;
          }
          cur.appendChild(n);
        });
        extra.innerHTML = '';
        extra.className = 'wb-extra';
        panes.filter((p) => p !== scores).forEach((p) => extra.appendChild(p));
      }
      if (notes) {
        const g = $('div', { class: 'rpane guide' }); g.dataset.tab = 'Guide';
        g.appendChild(notes); notes.hidden = false; panes.push(g);
        results.appendChild(g);
      }
      if (panes.includes(scores)) results.insertBefore(scores, results.firstChild);
      const tabs = $('div', { class: 'rtabs', role: 'tablist' });
      if (!panes.some((p) => p.dataset.tab === activeTab)) activeTab = panes[0] && panes[0].dataset.tab;
      panes.forEach((p) => {
        const b = $('button', { type: 'button', role: 'tab', 'aria-selected': String(p.dataset.tab === activeTab) }, p.dataset.tab);
        b.addEventListener('click', () => { activeTab = p.dataset.tab; rerender(); });
        tabs.appendChild(b);
        p.hidden = p.dataset.tab !== activeTab;
      });
      results.insertBefore(tabs, results.firstChild);
    }

    return {
      fam, controls, action, data, dataRow, plotArea, viewbar, viewCtl, results, tabify,
      isView: (id) => viewIds.includes(id),
      place(d, el) {
        if (viewIds.includes(d.id)) { el.classList.add('wb-vfield'); viewCtl.appendChild(el); return; }
        (groupOf[d.id] || firstGroup).appendChild(el);
      },
      finish(legend, readout) {
        viewbar.appendChild(legend);
        if (viewCtl.children.length) viewbar.appendChild(viewCtl);
        viewbar.appendChild(readout);
        groupsEl.querySelectorAll('.wb-group').forEach((g) => { if (g.children.length < 2) g.remove(); });
      },
      setName(name) { data.querySelector('.wb-setname').textContent = name; }
    };
  };
  /* largest box a canvas may use inside the workbench (null outside it) */
  Lab.fitBox = function (canvas) {
    const box = canvas.closest && canvas.closest('.plot-fit');
    if (!box || !document.body.classList.contains('wb') || window.matchMedia('(max-width: 980px)').matches) return null;
    return { w: box.clientWidth, h: box.clientHeight };
  };
