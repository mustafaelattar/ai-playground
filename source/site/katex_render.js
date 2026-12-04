// Pre-render LaTeX to HTML at build time. stdin: JSON [[tex, displayMode], ...]  stdout: JSON [html, ...]
// Needs the katex npm package (npm i katex@0.16.11); set NODE_PATH to its node_modules.
const katex = require('katex');
let src = ''; process.stdin.on('data', d => src += d).on('end', () => {
  const out = JSON.parse(src).map(([tex, disp]) => katex.renderToString(tex, { displayMode: disp, throwOnError: true, strict: 'ignore', output: 'html' }));
  process.stdout.write(JSON.stringify(out));
});
