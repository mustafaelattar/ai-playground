import os
_HEAD = open(os.path.join(os.path.dirname(__file__), '..', 'module3-local', 'module3', 'index.html')).read().split('<div class="wrap">')[0]
_T = _HEAD[_HEAD.index('<title>'):_HEAD.index('</title>') + 8]
head = _HEAD.replace(_T, '<title>{TITLE}</title>')

def card(id, num, tag, name, desc, knobs):
    return f'<a class="card" href="{id}.html"><div class="card-top"><span class="num">{num}</span><span class="tag">{tag}</span></div><h3>{name}</h3><p>{desc}</p><div class="knobs"><b>Knobs:</b> {knobs}</div></a>'

def page(title, eyebrow, h1, lead, flow, groups, note, hero_js):
    out = head.replace('{TITLE}', title) + '<div class="wrap">\n  <header class="hero">\n    <div>\n'
    out += f'      <p class="eyebrow">{eyebrow}</p>\n      <h1>{h1}</h1>\n      <p class="lead">{lead}</p>\n    </div>\n    <canvas id="hero" width="440" height="440" aria-hidden="true"></canvas>\n  </header>\n'
    out += '  <div class="flow" aria-label="How every lab works">\n' + ''.join(f'    <div><span class="n">{i+1}</span><h2>{h}</h2><p>{p}</p></div>\n' for i, (h, p) in enumerate(flow)) + '  </div>\n'
    for gi, (h, p, cards) in enumerate(groups):
        out += f'  <section class="group" aria-labelledby="g-{gi}"><div class="group-h"><h2 id="g-{gi}">{h}</h2><p>{p}</p></div><div class="cards">\n' + ''.join(card(*c) for c in cards) + '\n  </div></section>\n'
    out += f'  <p class="note"><strong>Suggested order:</strong> {note}</p>\n</div>\n\n<script>\n(function () {{\n  const cv = document.getElementById(\'hero\');\n  function draw() {{\n    const cs = getComputedStyle(document.documentElement), col = i => cs.getPropertyValue(\'--c\' + i).trim(), bg = cs.getPropertyValue(\'--plot\').trim(), ink = cs.getPropertyValue(\'--ink\').trim(), acc = cs.getPropertyValue(\'--accent\').trim(), line = cs.getPropertyValue(\'--line\').trim();\n    const ctx = cv.getContext(\'2d\'), W = 440;\n    ctx.fillStyle = bg; ctx.fillRect(0, 0, W, W);\n{hero_js}\n  }}\n  draw();\n  const mq = matchMedia(\'(prefers-color-scheme: dark)\'); if (mq.addEventListener) mq.addEventListener(\'change\', draw);\n  new MutationObserver(draw).observe(document.documentElement, {{ attributes: true, attributeFilter: [\'data-theme\'] }});\n}})();\n</script>\n</body>\n</html>\n'
    return out

