#!/usr/bin/env python3
"""Build the AI Playground course site: home page, lecture notes and lab links.

Run from the repository root:  python3 source/site/build_site.py
It reads lab metadata from moduleN/index.html and each lab page, the lecture
text from source/site/content/mN.py, and writes:
  index.html                     course home
  notes/notes.css                shared style for the notes
  notes/moduleN/index.html       module overview
  notes/moduleN/<lab-id>.html    one lecture per lab
It also adds a "Notes" link to every lab page header and a course link to the
module indexes and to playground.html. Safe to run again (idempotent).
Screenshots in notes/img/ are made separately by shoot.js.
"""
import html, importlib.util, json, os, re

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
HERE = os.path.dirname(os.path.abspath(__file__))
MODS = range(6)
SITE = "https://ai-playground.melattar.com"

def rd(p): return open(os.path.join(ROOT, p), encoding='utf-8').read()
def wr(p, s):
    p = os.path.join(ROOT, p); os.makedirs(os.path.dirname(p), exist_ok=True)
    open(p, 'w', encoding='utf-8').write(s)
def cur(c): return ' aria-current="page"' if c else ''
def esc(s): return html.escape(s, quote=True)
def strip(s): return re.sub(r'\s+', ' ', html.unescape(re.sub(r'<[^>]+>', ' ', s))).strip()

def load_content(n):
    spec = importlib.util.spec_from_file_location(f'm{n}', os.path.join(HERE, 'content', f'm{n}.py'))
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m

TEXC = {}
def aligned(lines): return r'\begin{aligned}' + r' \\[4pt] '.join(lines) + r'\end{aligned}'
def tex(src, disp):
    return TEXC[(src, disp)]
def inline(t): return re.sub(r'\$(.+?)\$', lambda m: tex(m.group(1), False), t)
def collect_tex(MATH):
    keys = set()
    for d in MATH.values():
        for _, e in d['eqs']: keys.add((e, True))
        for c in d['calc']:
            if isinstance(c, list): keys.add((aligned(c), True))
            else: keys.update((m, False) for m in re.findall(r'\$(.+?)\$', c))
    return keys
def collect_expl(EX):
    keys = set()
    def txt(t): keys.update((m, False) for m in re.findall(r'\$(.+?)\$', t))
    for d in EX.values():
        for t in d.get('more', []) + [d.get('intro', '')]: txt(t)
        for before, syms, after in d['eqs']:
            txt(before); txt(after)
            for sym, mean in syms: keys.add((sym, False)); txt(mean)
    return keys
def render_tex(keys):
    import subprocess
    keys = sorted(keys); env = dict(os.environ)
    out = subprocess.run(['node', os.path.join(HERE, 'katex_render.js')], input=json.dumps(keys), capture_output=True, text=True, env=env)
    if out.returncode: raise SystemExit(out.stderr)
    TEXC.update(zip(keys, json.loads(out.stdout)))

def numkey(num): a, b = num.split('.'); return (int(a), int(b))

# ---------- read the existing labs ----------
def read_module(n):
    s = rd(f'module{n}/index.html')
    mod = dict(n=n, lead=strip(re.search(r'class="lead">(.*?)</p>', s, re.S).group(1)), groups=[], labs={})
    for g in re.finditer(r'<section class="group".*?<h2[^>]*>(.*?)</h2><p>(.*?)</p>(.*?)</section>', s, re.S):
        grp = dict(title=strip(g.group(1)), text=strip(g.group(2)), ids=[])
        for c in re.finditer(r'<a class="card" href="(.*?)\.html".*?class="num">(.*?)<.*?class="tag">(.*?)<.*?<h3>(.*?)</h3><p>(.*?)</p><div class="knobs"><b>Knobs:</b>(.*?)</div>', g.group(3), re.S):
            lid, num, tag, title, desc, knobs = c.groups()
            page = rd(f'module{n}/{lid}.html')
            tries = []
            t = re.search(r'<h2>Try this</h2>\s*<ul>(.*?)</ul>', page, re.S)
            if t: tries = [li for li in re.findall(r'<li>(.*?)</li>', t.group(1), re.S)]
            lead = re.search(r'<p class="lead">(.*?)</p>', page, re.S)
            mod['labs'][lid] = dict(id=lid, num=num, tag=tag, title=strip(title), desc=strip(desc),
                                   knobs=strip(knobs), tries=tries, lablead=strip(lead.group(1)) if lead else '', group=grp['title'])
            grp['ids'].append(lid)
        mod['groups'].append(grp)
    return mod

# ---------- shared bits ----------
FONTS = ('<link rel="preconnect" href="https://fonts.googleapis.com"><link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>\n'
         '<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500;600&family=IBM+Plex+Sans:ital,wght@0,400;0,500;0,600;1,400&family=Space+Grotesk:wght@500;600;700&display=swap">')

AUTHOR = 'Mustafa Elattar'
AUTHOR_URL = 'https://github.com/mustafaelattar'
SITE = 'https://ai-playground.melattar.com/'
CORE_KW = ['Mustafa Elattar', 'AI Playground', 'machine learning course', 'artificial intelligence', 'interactive AI labs', 'AI lecture notes']
URLS = []  # every page, for sitemap.xml

def kwlist(kw):
    out, seen = [], set()
    for k in list(kw) + CORE_KW:
        k = strip(k).strip()
        if k and k.lower() not in seen: seen.add(k.lower()); out.append(k)
    return out

def seo(title, desc, path, kw=(), kind='LearningResource'):
    """Author, keywords, canonical URL, social cards and schema.org data for one page."""
    url = SITE + ('' if path == 'index.html' else path); URLS.append(url)
    desc = strip(desc); kws = kwlist(kw)
    me = {'@type': 'Person', 'name': AUTHOR, 'url': AUTHOR_URL}
    ld = {'@context': 'https://schema.org', '@type': kind, 'name': title, 'description': desc, 'url': url,
          'inLanguage': 'en', 'keywords': ', '.join(kws), 'author': me, 'isAccessibleForFree': True}
    if kind == 'Course': ld['provider'] = me
    else: ld['isPartOf'] = {'@type': 'Course', 'name': 'AI Playground', 'url': SITE, 'provider': me}
    js = json.dumps(ld, ensure_ascii=False).replace('</', '<\\/')
    return (f'<meta name="author" content="{AUTHOR}">\n<meta name="keywords" content="{esc(", ".join(kws))}">\n'
            f'<link rel="canonical" href="{url}">\n<meta property="og:type" content="website">\n'
            f'<meta property="og:site_name" content="AI Playground by {AUTHOR}">\n<meta property="og:url" content="{url}">\n'
            f'<meta name="twitter:card" content="summary">\n<script type="application/ld+json">{js}</script>\n')

def head(title, desc, css, extra='', path='', kw=(), kind='LearningResource'):
    return f'''<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{esc(title)}</title>
<script src="{css.rsplit('notes/', 1)[0] if 'notes/' in css else '../../'}theme.js"></script>
<meta name="description" content="{esc(strip(desc))}">
<meta property="og:title" content="{esc(title)}">
<meta property="og:description" content="{esc(strip(desc))}">
{seo(title, desc, path, kw, kind)}{FONTS}
<link rel="stylesheet" href="{css}">
{extra}</head>
'''

def topbar(base, active):
    items = [('Course', f'{base}index.html#syllabus', 'course'), ('Labs', f'{base}module0/index.html', 'labs'), ('Playground', f'{base}playground.html', 'play')]
    links = ''.join(f'<a href="{h}"{cur(k == active)}>{t}</a>' for t, h, k in items)
    return (f'<header class="site"><div class="site-in"><div class="site-l"><span data-theme-slot></span><a class="logo" href="{base}index.html"><span class="mark" aria-hidden="true"></span>AI Playground</a></div>'
            f'<nav aria-label="Site">{links}</nav></div></header>')

def FOOT(base, kw=()):
    tags = ''.join(f'<li>{esc(k)}</li>' for k in kwlist(kw) if k != AUTHOR)
    return (f'<footer class="site-foot"><div class="site-in"><div class="foot-about">'
            f'<p>AI Playground: interactive lecture notes and labs for learning how AI works, created by '
            f'<a rel="author" href="{AUTHOR_URL}"><b>{AUTHOR}</b></a>.</p>'
            f'<p class="foot-kw-h">Topics on this page</p><ul class="foot-kw">{tags}</ul></div>'
            f'<p class="foot-links"><a href="{base}index.html">Course home</a> · <a href="{base}playground.html">All labs in one file</a> · '
            f'<a href="https://github.com/mustafaelattar/ai-playground">Source</a><br>© 2026 {AUTHOR}</p></div></footer>')

PRINT_JS = '<script>addEventListener("beforeprint",()=>document.querySelectorAll("details").forEach(d=>d.open=true));</script>'

# ---------- topic page ----------
def topic_page(n, M, mod, order, i):
    T = order[i]; lab = mod['labs'][T['id']]; base = '../../'
    prev = order[i - 1] if i > 0 else None; nxt = order[i + 1] if i + 1 < len(order) else None
    labs = mod['labs']
    side = ''.join(
        f'<li><a href="{t["id"]}.html"{cur(t is T)}><span class="n">{labs[t["id"]]["num"]}</span>{esc(labs[t["id"]]["title"])}</a></li>'
        for t in order)
    X = M.MATH[T['id']]; key = f'm{n}/{T["id"]}'
    figure = (f'<figure class="fig"><img src="../fig/m{n}-{T["id"]}.svg" alt="{esc(CAPS[key])}" loading="lazy">'
              f'<figcaption><b>Figure {lab["num"]}.</b> {esc(CAPS[key])}</figcaption></figure>')
    E = M.EXPL[T['id']]
    paras = [f'<p>{inline(p)}</p>' for p in T['body'] + E['more']]
    body = paras[0] + figure + ''.join(paras[1:])
    assert len(E['eqs']) == len(X['eqs']), T['id']
    def step(le, ex):
        (l, e), (before, syms, after) = le, ex
        dl = ''.join(f'<div><dt>{tex(sy, False)}</dt><dd>{inline(m)}</dd></div>' for sy, m in syms)
        return (f'<div class="eq-step">' + (f'<p>{inline(before)}</p>' if before else '') +
                f'<div class="eq"><span class="eq-l">{esc(l)}</span><div class="eq-f">{tex(e, True)}</div></div>'
                + (f'<dl class="sym"><p class="sym-h">where</p>{dl}</dl>' if syms else '') + (f'<p>{inline(after)}</p>' if after else '') + '</div>')
    maths = (f'<p>{inline(E["intro"])}</p>' if E.get('intro') else '') + ''.join(step(a, b) for a, b in zip(X['eqs'], E['eqs']))
    calc = ''.join(f'<div class="calc-m">{tex(aligned(c), True)}</div>' if isinstance(c, list) else f'<p>{inline(c)}</p>' for c in X['calc'])
    tries = ''.join(f'<li>{t}</li>' for t in lab['tries'])
    pit = ''.join(f'<li>{p}</li>' for p in T['pitfalls'])
    quiz = ''.join(f'<details><summary><span class="qn">Q{k+1}</span>{q}</summary><p>{a}</p></details>' for k, (q, a) in enumerate(T['quiz']))
    terms = ''.join(f'<div><dt>{t}</dt><dd>{d}</dd></div>' for t, d in T['terms'])
    pager = '<nav class="pager" aria-label="Lectures">'
    pager += (f'<a class="prev" href="{prev["id"]}.html"><span>Previous</span>{labs[prev["id"]]["num"]} {esc(labs[prev["id"]]["title"])}</a>' if prev
              else f'<a class="prev" href="index.html"><span>Back to</span>Module {n} overview</a>')
    if nxt:
        pager += f'<a class="next" href="{nxt["id"]}.html"><span>Next</span>{labs[nxt["id"]]["num"]} {esc(labs[nxt["id"]]["title"])}</a>'
    elif n + 1 in MODS:
        pager += f'<a class="next" href="../module{n+1}/index.html"><span>Next module</span>Module {n+1} overview</a>'
    pager += '</nav>'
    labhref = f'{base}module{n}/{T["id"]}.html'
    title = f'{lab["num"]} {lab["title"]}: lecture notes · AI Playground'
    kw = [lab['title'], M.MODULE['title']] + [t for t, _ in T['terms']]
    return head(title, strip(T['idea']), '../notes.css', '<link rel="stylesheet" href="../katex/katex.min.css">\n',
                f'notes/module{n}/{T["id"]}.html', kw) + f'''<body>
{topbar(base, 'course')}
<div class="doc">
<aside class="toc" aria-label="Module {n} lectures">
  <a class="toc-mod" href="index.html"><span>Module {n}</span>{esc(M.MODULE['title'])}</a>
  <ol>{side}</ol>
</aside>
<main class="article">
  <p class="crumbs"><a href="{base}index.html">Course</a> / <a href="index.html">Module {n}</a> / Lecture {lab['num']}</p>
  <header class="art-head">
    <p class="eyebrow">Lecture {lab['num']} <span class="tag t-{lab['tag'].lower()}">{lab['tag']}</span> <span class="mins">{T['minutes']} min read</span></p>
    <h1>{esc(lab['title'])}</h1>
    <p class="lead">{T['idea']}</p>
  </header>
  <a class="demo" href="{labhref}">
    <img src="../img/m{n}-{T['id']}.jpg" alt="Screenshot of the {esc(lab['title'])} lab" width="1440" height="900" loading="lazy">
    <span class="demo-cap"><span class="demo-k">Live demo · Lab {lab['num']}</span><b>{esc(lab['desc'])}</b><span class="demo-knobs">You control: {esc(lab['knobs'])}</span><span class="btn">Open the lab →</span></span>
  </a>
  <section><h2>The idea</h2>{body}</section>
  <section class="maths"><h2>The maths</h2>{maths}</section>
  <section><h2>Worked example</h2><div class="example">{calc}</div></section>
  <section class="try"><h2>Try it in the lab</h2><p>Open the <a href="{labhref}">{esc(lab['title'])} lab</a> beside these notes and work through these experiments. Every lab follows the same three steps: choose the data, set the parameters, then train and test.</p><ol>{tries}</ol>
    <p class="also"><a class="btn" href="{labhref}">Open the lab</a> <a class="btn ghost" href="{base}playground.html#/m{n}/{T['id']}">Open in the all-in-one playground</a></p></section>
  <section><h2>Common mistakes</h2><ul class="pit">{pit}</ul></section>
  <section><h2>Check yourself</h2><div class="quiz">{quiz}</div><p class="hint">Click a question to reveal the answer. Try to answer first.</p></section>
  <section><h2>Key terms</h2><dl class="terms">{terms}</dl></section>
  {pager}
</main>
</div>
{FOOT(base, kw)}
{PRINT_JS}
</body>
</html>
'''

# ---------- module overview ----------
def module_page(n, M, mod, order):
    base = '../../'; labs = mod['labs']; byid = {t['id']: t for t in order}
    total = sum(t['minutes'] for t in order)
    outs = ''.join(f'<li>{o}</li>' for o in M.MODULE['outcomes'])
    groups = ''
    for g in mod['groups']:
        cards = ''
        for lid in sorted(g['ids'], key=lambda x: numkey(labs[x]['num'])):
            L = labs[lid]; T = byid[lid]
            cards += (f'<article class="lec"><a class="lec-main" href="{lid}.html"><div class="lec-top"><span class="num">{L["num"]}</span>'
                      f'<span class="tag t-{L["tag"].lower()}">{L["tag"]}</span><span class="mins">{T["minutes"]} min</span></div>'
                      f'<h3>{esc(L["title"])}</h3><p>{T["idea"]}</p></a>'
                      f'<div class="lec-links"><a href="{lid}.html">Read the notes</a><a href="{base}module{n}/{lid}.html">Open the lab →</a></div></article>')
        groups += f'<section class="grp"><div class="grp-h"><h2>{esc(g["title"])}</h2><p>{esc(g["text"])}</p></div><div class="lecs">{cards}</div></section>'
    first = order[0]['id']
    pn = f'<a class="prev" href="../module{n-1}/index.html"><span>Previous module</span>Module {n-1}</a>' if n - 1 in MODS else '<a class="prev" href="../../index.html"><span>Back to</span>Course home</a>'
    nx = f'<a class="next" href="../module{n+1}/index.html"><span>Next module</span>Module {n+1}</a>' if n + 1 in MODS else ''
    title = f'Module {n}: {M.MODULE["title"]} · AI Playground lecture notes'
    kw = [M.MODULE['title']] + [mod['labs'][t['id']]['title'] for t in order]
    return head(title, M.MODULE['summary'], '../notes.css', '', f'notes/module{n}/index.html', kw) + f'''<body>
{topbar(base, 'course')}
<main class="wide">
  <p class="crumbs"><a href="{base}index.html">Course</a> / Module {n}</p>
  <header class="mod-hero">
    <div>
      <p class="eyebrow">Module {n} · {len(order)} lectures · about {round(total/60*2)/2:g} hours of reading</p>
      <h1>{esc(M.MODULE['title'])}</h1>
      <p class="lead">{M.MODULE['summary']}</p>
      <p class="cta"><a class="btn" href="{first}.html">Start with lecture {labs[first]['num']}</a><a class="btn ghost" href="{base}module{n}/index.html">Browse the labs</a></p>
    </div>
    <img src="../img/m{n}-{first}.jpg" alt="" width="1440" height="900">
  </header>
  <div class="mod-meta">
    <section><h2>By the end you can</h2><ul class="outcomes">{outs}</ul></section>
    <section><h2>Before you start</h2><p>{M.MODULE['prereq']}</p><h2>How each lecture works</h2><ol class="steps"><li><b>Read</b> the idea, the maths and a worked example.</li><li><b>Try</b> the guided experiments in the live lab.</li><li><b>Check</b> yourself with the questions at the end.</li></ol></section>
  </div>
  {groups}
  <nav class="pager">{pn}{nx}</nav>
</main>
{FOOT(base, kw)}
</body>
</html>
'''

# ---------- home ----------
def home_page(allmods):
    nlec = sum(len(o) for _, _, _, o in allmods)
    hours = sum(t['minutes'] for _, _, _, o in allmods for t in o) / 60
    kw = [M.MODULE['title'] for _, M, _, _ in allmods] + ['neural networks', 'deep learning', 'learn AI online']
    mods = ''
    for n, M, mod, order in allmods:
        labs = mod['labs']
        lis = ''.join(f'<li><a href="notes/module{n}/{t["id"]}.html"><span class="n">{labs[t["id"]]["num"]}</span>{esc(labs[t["id"]]["title"])}</a></li>' for t in order)
        mods += f'''<article class="mod" id="m{n}">
  <a class="mod-img" href="notes/module{n}/index.html"><img src="notes/img/m{n}-{order[0]['id'] if n != 4 else 'cnn'}.jpg" alt="" width="1440" height="900" loading="lazy"></a>
  <div class="mod-body">
    <p class="eyebrow">Module {n} · {len(order)} lectures and labs</p>
    <h3><a href="notes/module{n}/index.html">{esc(M.MODULE['title'])}</a></h3>
    <p>{M.MODULE['summary']}</p>
    <ol class="mod-list">{lis}</ol>
    <p class="mod-links"><a class="btn" href="notes/module{n}/index.html">Lecture notes</a><a class="btn ghost" href="module{n}/index.html">Labs</a></p>
  </div>
</article>'''
    feat = [(4, 'cnn', 'Train a CNN in your browser, then test it on your own drawing.'),
            (3, 'mlp', 'Build a network and watch its boundary take shape, epoch by epoch.'),
            (5, 'word-embeddings', 'Learn word vectors and test analogies like king − man + woman.'),
            (0, 'gradient-descent', 'Replay gradient descent step by step on the loss landscape.')]
    lab_by = {(n, lid): mod['labs'][lid] for n, _, mod, _ in allmods for lid in mod['labs']}
    feats = ''.join(f'<a class="feat" href="notes/module{n}/{lid}.html"><img src="notes/img/m{n}-{lid}.jpg" alt="" width="1440" height="900" loading="lazy">'
                    f'<span><span class="num">{lab_by[(n, lid)]["num"]}</span> <b>{esc(lab_by[(n, lid)]["title"])}</b><br>{esc(txt)}</span></a>' for n, lid, txt in feat)
    return head('AI Playground: learn how AI works, hands-on',
                f'A free course of {nlec} lectures, each paired with an interactive lab that runs in your browser: from data and loss functions to CNNs and sequence models.',
                'notes/notes.css', '', 'index.html', kw, 'Course') + f'''<body class="home">
{topbar('', '')}
<main>
<section class="hero"><div class="hero-in">
  <div>
    <p class="eyebrow">A hands-on course in how AI works</p>
    <h1>Learn AI by taking it apart.</h1>
    <p class="lead">{nlec} short lectures, each built around a live lab you can poke at. Read the idea, change the data and the settings, train the model in your browser, and see why it behaves the way it does. From the first ideas of machine learning to convolutional and recurrent networks.</p>
    <p class="cta"><a class="btn" href="notes/module0/index.html">Start the course</a><a class="btn ghost" href="#syllabus">See the syllabus</a></p>
    <ul class="stats"><li><b>{len(allmods)}</b> modules</li><li><b>{nlec}</b> lectures</li><li><b>{nlec}</b> live labs</li><li><b>~{round(hours)}</b> hours of reading</li></ul>
  </div>
  <a class="hero-shot" href="notes/module4/cnn.html"><img src="notes/img/m4-cnn.jpg" alt="The CNN lab: draw a digit and watch the network classify it" width="1440" height="900"></a>
</div></section>

<section class="how wide"><h2 class="sr">How it works</h2>
  <div><span class="n">1</span><h3>Read the lecture</h3><p>The big idea in plain words, the maths in small doses, and a worked example with real numbers.</p></div>
  <div><span class="n">2</span><h3>Run the lab</h3><p>Every lecture links to a live demo. Guided experiments tell you what to change and what to look for.</p></div>
  <div><span class="n">3</span><h3>Check yourself</h3><p>Questions with hidden answers, common mistakes to avoid, and the key terms to remember.</p></div>
</section>

<section class="feats wide"><div class="sec-h"><h2>Some of the demos</h2><p>Everything runs in the browser. No installs, no accounts, no server.</p></div><div class="feat-grid">{feats}</div></section>

<section class="syllabus wide" id="syllabus"><div class="sec-h"><h2>Syllabus</h2><p>Work through the modules in order, or jump to any lecture. Core lectures are the essentials; Plus and Stretch go further.</p></div>
{mods}
<article class="mod soon"><div class="mod-body"><p class="eyebrow">Coming next</p><h3>Attention, transformers and beyond</h3><p>Attention and the transformer, large language models, vision–language models, and more. Module 5 ends exactly where attention begins.</p></div></article>
</section>

<section class="teach wide"><h2>For teachers</h2><div class="teach-grid">
  <p><b>One lecture, one lesson.</b> Each lecture takes 15–35 minutes to read and pairs with one lab, so it fits a class period: present the idea, let students run the guided experiments, then use the questions as an exit check.</p>
  <p><b>Print or project.</b> The notes print cleanly with all answers shown. Labs fit one screen on a laptop or projector.</p>
  <p><b>Works offline.</b> <a href="playground.html">The all-in-one playground</a> is a single HTML file with every lab inside. Save it once and it runs without internet.</p>
</div></section>
</main>
{FOOT('', kw)}
</body>
</html>
'''

# ---------- injections into existing pages ----------
NOTE_MARK = 'data-notes-link'
THEME_TAG = '<script data-theme-js src="../theme.js"></script>\n'
def add_theme_head(s):
    s = re.sub(r'<script data-theme-js[^>]*></script>\n', '', s)
    i = s.index('<meta charset="utf-8">\n') + len('<meta charset="utf-8">\n')
    return s[:i] + THEME_TAG + s[i:]

def inject_lab(n, lid, prev, nxt, labs):
    """Add a theme switch and a "Notes" button to the lab's header bar (built by Lab.workbench at runtime),
    and point its previous/next buttons at the neighbouring lectures' notes."""
    p = f'module{n}/{lid}.html'; s = add_theme_head(rd(p))
    s = re.sub(r'<script data-notes-link>.*?</script>\n', '', s)  # replace an older version
    href = f'../notes/module{n}/{lid}.html'
    def lec(t): return (f'../notes/module{n}/{t["id"]}.html', f'Lecture {labs[t["id"]]["num"]}', labs[t['id']]['title'])
    P = lec(prev) if prev else (f'../notes/module{n}/index.html', f'Module {n}', 'Lecture notes overview')
    N = lec(nxt) if nxt else ((f'../notes/module{n+1}/index.html', f'Module {n+1}', 'Lecture notes overview') if n + 1 in MODS
                               else (f'../notes/module{n}/index.html', f'Module {n}', 'Lecture notes overview'))
    pj = json.dumps({'prev': P, 'next': N}).replace('</', '<\\/')
    js = (f'<script {NOTE_MARK}>(function(){{var L={pj};function add(){{'
          f'var h=document.querySelector(".wb-head"),pg=h&&h.querySelector(".wb-pager");if(!h||!pg||!pg.querySelector("a"))return false;'
          f'if(!h.querySelector(".theme-tg")&&window.aipThemeBtn)h.insertBefore(window.aipThemeBtn(),h.firstChild);'
          f'if(!h.querySelector(".wb-notes")){{var a=document.createElement("a");a.className="wb-back wb-notes";a.href="{href}";'
          f'a.title="Lecture notes for this lab";a.textContent="Notes";h.insertBefore(a,pg);}}'
          f'[["prev","← "],["next",""]].forEach(function(k){{var a=pg.querySelector("a."+k[0]),v=L[k[0]];if(!a)return;'
          f'a.href=v[0];a.title=v[1]+": "+v[2]+" (lecture notes)";a.innerHTML="<span>"+(k[0]=="prev"?"← "+v[1]:v[1]+" →")+"</span>"+v[2];}});return true;}}'
          f'var k=0;(function t(){{if(!add()&&k++<100)setTimeout(t,100);}})();}})();</script>\n')
    i = s.rindex('</body>')
    wr(p, s[:i] + js + s[i:])

def inject_module_index(n):
    p = f'module{n}/index.html'; s = add_theme_head(rd(p))
    s = re.sub(r'<p data-notes-link[^>]*>.*?</p>', '', s, count=1)
    bar = (f'<p {NOTE_MARK} style="margin:0;padding:12px 0;border-bottom:1px solid var(--line);font-size:14px;display:flex;flex-wrap:wrap;align-items:center;gap:6px 18px">'
           f'<span data-theme-slot></span><a href="../index.html">← Course home</a><a href="../notes/module{n}/index.html">Lecture notes for this module</a>'
           f'<a href="../playground.html">All labs in one file</a></p>')
    s2 = s.replace('<div class="wrap">', '<div class="wrap">' + bar, 1)
    assert s2 != s, p
    wr(p, s2)

def inject_playground():
    p = 'playground.html'; s = rd(p).replace('<script data-theme-js src="../theme.js"></script>\n', '')
    s = re.sub(r'<script data-theme-js[^>]*></script>\n', '', s)
    i = s.index('<meta charset="utf-8">\n') + len('<meta charset="utf-8">\n')
    s = s[:i] + '<script data-theme-js src="theme.js"></script>\n' + s[i:]
    s = re.sub(r'<div data-notes-link[^>]*>.*?</div>', '', s, count=1, flags=re.S)
    s = re.sub(r'<a data-notes-link[^>]*>.*?</a>', '', s, count=1)
    link = (f'<div {NOTE_MARK} style="display:flex;align-items:center;gap:10px;margin:-4px 10px 12px"><span data-theme-slot></span>'
            f'<a href="index.html" style="font:600 13px var(--f-body);color:var(--accent);text-decoration:none">← Course home and notes</a></div>')
    s2 = s.replace('<div id="tree"></div>', link + '<div id="tree"></div>', 1)
    assert s2 != s
    wr(p, s2)

SEO_RE = re.compile(r'<!--seo-->.*?<!--/seo-->\n?', re.S)
def inject_seo(p, title, desc, kw, kind='LearningResource', footer=False):
    """Add author/keyword metadata (and optionally a visible credit footer) to a page we don't generate."""
    s = SEO_RE.sub('', rd(p))
    i = s.index('</head>')
    s = s[:i] + f'<!--seo-->\n<meta name="description" content="{esc(strip(desc))}">\n{seo(title, desc, p, kw, kind)}<!--/seo-->\n' + s[i:]
    if footer is True:
        tags = ', '.join(esc(k) for k in kwlist(kw) if k != AUTHOR)
        f = (f'<!--seo--><footer style="max-width:1120px;margin:40px auto 0;padding:20px 16px 36px;border-top:1px solid var(--line);'
             f'color:var(--muted);font-size:13.5px;line-height:1.6"><p style="margin:0 0 6px">AI Playground: interactive labs and lecture notes for learning how AI works, '
             f'created by <a rel="author" href="{AUTHOR_URL}" style="color:inherit"><b>{AUTHOR}</b></a>.</p>'
             f'<p style="margin:0"><b>Topics:</b> {tags}</p></footer><!--/seo-->\n')
        i = s.rindex('</body>'); s = s[:i] + f + s[i:]
    if footer == 'lab':
        tags = ', '.join(esc(k) for k in kwlist(kw)[:6] if k != AUTHOR)
        f = (f'<!--seo--><footer class="lab-credit" style="flex:none;max-width:1720px;width:100%;margin:6px auto 0;padding:0 16px;box-sizing:border-box;'
             f'font-size:11.5px;line-height:1.4;color:var(--muted);white-space:nowrap;overflow:hidden;text-overflow:ellipsis">'
             f'AI Playground by <a rel="author" href="{AUTHOR_URL}" style="color:inherit"><b>{AUTHOR}</b></a> · {tags}</footer><!--/seo-->\n')
        i = s.rindex('</body>'); s = s[:i] + f + s[i:]
    wr(p, s)

def load_expl(n):
    sp = importlib.util.spec_from_file_location(f'expl{n}', os.path.join(HERE, 'content', f'expl{n}.py')); ee = importlib.util.module_from_spec(sp); sp.loader.exec_module(ee)
    return ee.EXPL

CAPS = {}
def main():
    CAPS.update(json.load(open(os.path.join(ROOT, 'notes', 'fig', 'captions.json'), encoding='utf-8')))
    keys = set()
    for n in MODS:
        sp = importlib.util.spec_from_file_location(f'math{n}', os.path.join(HERE, 'content', f'math{n}.py')); mm = importlib.util.module_from_spec(sp); sp.loader.exec_module(mm)
        keys |= collect_tex(mm.MATH)
        keys |= collect_expl(load_expl(n))
        for T in load_content(n).TOPICS: keys |= {(m, False) for p in T['body'] for m in re.findall(r'\$(.+?)\$', p)}
    render_tex(keys)
    allmods = []
    for n in MODS:
        M = load_content(n); mod = read_module(n)
        sp = importlib.util.spec_from_file_location(f'math{n}', os.path.join(HERE, 'content', f'math{n}.py')); mm = importlib.util.module_from_spec(sp); sp.loader.exec_module(mm)
        M.EXPL = load_expl(n); assert set(M.EXPL) == {t['id'] for t in M.TOPICS}, (n, set(M.EXPL) ^ {t['id'] for t in M.TOPICS})
        M.MATH = mm.MATH; assert set(M.MATH) == {t['id'] for t in M.TOPICS}, n
        ids = set(mod['labs']); tids = [t['id'] for t in M.TOPICS]
        assert ids == set(tids), (n, ids ^ set(tids))
        order = sorted(M.TOPICS, key=lambda t: numkey(mod['labs'][t['id']]['num']))
        allmods.append((n, M, mod, order))
        for i, T in enumerate(order):
            wr(f'notes/module{n}/{T["id"]}.html', topic_page(n, M, mod, order, i))
            inject_lab(n, T['id'], order[i - 1] if i else None, order[i + 1] if i + 1 < len(order) else None, mod['labs'])
            L = mod['labs'][T['id']]
            inject_seo(f'module{n}/{T["id"]}.html', f'{L["num"]} {L["title"]} lab · AI Playground',
                       L['lablead'] or T['idea'], [L['title'], M.MODULE['title'], 'interactive demo'] + [t for t, _ in T['terms']], footer='lab')
        wr(f'notes/module{n}/index.html', module_page(n, M, mod, order))
        inject_module_index(n)
        inject_seo(f'module{n}/index.html', f'Module {n}: {M.MODULE["title"]} labs · AI Playground', M.MODULE['summary'],
                   [M.MODULE['title']] + [mod['labs'][t['id']]['title'] for t in order], footer=True)
    wr('theme.js', open(os.path.join(HERE, 'theme.js'), encoding='utf-8').read())
    wr('notes/notes.css', open(os.path.join(HERE, 'notes.css'), encoding='utf-8').read())
    wr('index.html', home_page(allmods))
    inject_playground()
    inject_seo('playground.html', 'AI Playground: every lab in one page', f'All {sum(len(o) for *_, o in allmods)} interactive AI labs in one page, from vectors and loss functions to neural networks, CNNs and sequence models.',
               [M.MODULE['title'] for _, M, _, _ in allmods] + ['interactive demo'])
    wr('sitemap.xml', '<?xml version="1.0" encoding="UTF-8"?>\n<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">\n'
       + ''.join(f'<url><loc>{u}</loc></url>\n' for u in URLS) + '</urlset>\n')
    wr('robots.txt', f'User-agent: *\nAllow: /\nSitemap: {SITE}sitemap.xml\n')
    # list of every lab for the screenshot script
    wr('source/site/labs.json', json.dumps([f'module{n}/{t["id"]}' for n, _, _, o in allmods for t in o], indent=0))
    print('built', sum(len(o) for *_, o in allmods), 'lectures')

if __name__ == '__main__':
    main()
