// Screenshot every lab for the lecture notes.  Usage (from repo root, with a static server on :8765):
//   node source/site/shoot.js [outdir]   then shrink with shrink.py
const { chromium } = require('playwright');
const labs = require('./labs.json');
const out = process.argv[2] || 'notes/img-raw';
(async () => {
  const b = await chromium.launch();
  const p = await b.newPage({ viewport: { width: 1440, height: 900 }, deviceScaleFactor: 1, colorScheme: 'light' });
  const errs = [];
  p.on('pageerror', e => errs.push(p.url() + ' ' + e.message));
  for (const l of labs) {
    await p.goto('http://localhost:8765/' + l + '.html', { waitUntil: 'networkidle' });
    await p.waitForTimeout(+process.env.WAIT || 2500);
    const [m, id] = l.split('/');
    await p.screenshot({ path: `${out}/m${m.slice(6)}-${id}.png` });
    process.stdout.write('.');
  }
  console.log('\n' + (errs.length ? errs.join('\n') : 'no page errors'));
  await b.close();
})();
