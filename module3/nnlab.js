/* Helpers shared by the Module 3 labs: wrap a trained network as a lab model, replay snapshots, loss charts. */
(function () {
  'use strict';
  const Lab = window.Lab;
  /* res: result of Lab.trainNet. Returns { cur, model fields }. cur.net is the network currently shown. */
  Lab.nnModel = function (res, extra) {
    const cur = { net: res.net, snap: null };
    const m = {
      cur,
      proba: (x) => Lab.predictNet(cur.net, res.feat(x)),
      predict: (x) => Lab.argmax(Lab.predictNet(cur.net, res.feat(x)))
    };
    return Object.assign(m, extra || {});
  };
  /* pick the snapshot nearest to a replay position (0..100 %) */
  Lab.snapAt = function (res, pct) {
    if (pct >= 100) return { epoch: res.hist.tr.length, net: res.net };
    const last = res.snaps[res.snaps.length - 1].epoch, target = (pct / 100) * last;
    let best = res.snaps[0];
    res.snaps.forEach((s) => { if (Math.abs(s.epoch - target) < Math.abs(best.epoch - target)) best = s; });
    return best;
  };
  Lab.lossCharts = function (res, marker) {
    const n = res.hist.tr.length, cap = Math.max(1.2, Math.min(3, res.hist.tr[0] * 1.3 || 1));
    return [
      { title: 'Loss while training', series: [{ label: 'training', values: res.hist.tr, color: 'c0' }, { label: 'test', values: res.hist.te, color: 'c1' }], marker, xlabel: 'epoch', yMin: 0, yMax: cap, note: '<span class="cls" style="background:var(--c0)"></span>training loss <span class="cls" style="background:var(--c1);margin-left:10px"></span>test loss (cross-entropy: lower is better)' },
      { title: 'Accuracy while training', series: [{ label: 'training', values: res.hist.trAcc, color: 'c0' }, { label: 'test', values: res.hist.teAcc, color: 'c1' }], marker, xlabel: 'epoch', yMin: 0, yMax: 1, note: '<span class="cls" style="background:var(--c0)"></span>training <span class="cls" style="background:var(--c1);margin-left:10px"></span>test' }
    ].map((c) => (n ? c : null)).filter(Boolean);
  };
  Lab.ACT_LABELS = { sigmoid: 'Sigmoid', tanh: 'Tanh', relu: 'ReLU', leaky: 'Leaky ReLU', linear: 'Linear (none)', step: 'Step' };
  Lab.actOptions = (keys) => keys.map((k) => [k, Lab.ACT_LABELS[k]]);
})();
