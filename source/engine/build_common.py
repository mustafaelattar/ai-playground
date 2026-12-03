import os, json

FONTS = '<link rel="preconnect" href="https://fonts.googleapis.com"><link rel="preconnect" href="https://fonts.gstatic.com" crossorigin><link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500;600&family=IBM+Plex+Sans:wght@400;500;600&family=Space+Grotesk:wght@500;600;700&display=swap">'

T = '''<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">
<title>{name} Lab</title>
{fonts}
<link rel="stylesheet" href="lab.css">
</head>
<body>
<header class="top"><a href="index.html">← {back}</a><span class="crumb">{kind} {num} · {level}</span></header>
<main class="wrap">
<section class="intro">
<p class="eyebrow">{num} · {task}</p>
<h1>{name}</h1>
<p class="lead">{lead}</p>
</section>
<div id="lab"></div>
<section class="notes">
<div><h2>How it works</h2><ol>{how}</ol></div>
<div><h2>Try this</h2><ul>{tries}</ul></div>
</section>
<nav class="pager" id="pager" aria-label="Other labs"></nav>
</main>
{scripts}
<script>
Lab.ALGOS = Lab.ALGOS2 = {algos};
Lab.MODULE_NAME = {modname};
{script}
</script>
</body>
</html>
'''

def build(out_dir, pages, back, scripts, kind='Lab'):
    algos = json.dumps([{'id': p['id'], 'num': p['num'], 'name': p.get('short', p['name'])} for p in pages], ensure_ascii=False)
    tags = '\n'.join(f'<script src="{s}"></script>' for s in scripts)
    for p in pages:
        out = T.format(fonts=FONTS, name=p['name'], num=p['num'], level=p['level'], task=p['task'], lead=p['lead'], back=back, kind=kind,
                       how=''.join(f'<li>{h}</li>' for h in p['how']), tries=''.join(f'<li>{t}</li>' for t in p['tries']),
                       scripts=tags, algos=algos, modname=json.dumps(back), script=p['script'].strip())
        open(os.path.join(out_dir, p['id'] + '.html'), 'w').write(out)
        print('wrote', p['id'])
