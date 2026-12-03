"""Combine the local module folders into one self-contained HTML file.
Usage: python3 build_combined.py  (reads /mnt/project-files/moduleN-local, writes ../ai-playground.html)"""
import json, re, hashlib, os, html
ROOT = '/mnt/project-files'
MODS = [('m0', 'module0-local/module0', 'Module 0', 'Foundations'),
        ('m1', 'module1-local', 'Module 1', 'Classic supervised learning'),
        ('m2', 'module2-local', 'Module 2', 'Unsupervised learning'),
        ('m3', 'module3-local/module3', 'Module 3', 'Neural networks'),
        ('m4', 'module4-local/module4', 'Module 4', 'Convolutional networks and computer vision'),
        ('m5', 'module5-local/module5', 'Module 5', 'Text and sequence models')]
assets, pages, modules = {}, {}, []

def asset(text):
    k = hashlib.md5(text.encode()).hexdigest()[:10]
    assets[k] = text
    return k

def numkey(n):
    a, b = n.split('.'); return (int(a), int(b))

for mid, folder, label, title in MODS:
    d = os.path.join(ROOT, folder)
    files = {}
    for f in os.listdir(d):
        if f.endswith(('.js', '.css')):
            t = open(os.path.join(d, f), encoding='utf-8').read()
            if mid == 'm2' and f == 'lab.js':  # fix pager label copied from Module 1
                t = t.replace('Module 1 overview', 'Module 2 overview')
            files[f] = asset(t)
    lead = ''
    labs = []
    for f in sorted(os.listdir(d)):
        if not f.endswith('.html'): continue
        src = open(os.path.join(d, f), encoding='utf-8').read()
        used = []
        def repl_css(m):
            used.append(files[m.group(1)]); return '<style data-asset="%s"></style>' % files[m.group(1)]
        def repl_js(m):
            used.append(files[m.group(1)]); return '<script data-asset="%s"></script>' % files[m.group(1)]
        src = re.sub(r'<link rel="stylesheet" href="([\w.-]+\.css)">', repl_css, src)
        src = re.sub(r'<script src="([\w.-]+\.js)"></script>', repl_js, src)
        assert not re.search(r'(src|href)="(?!https?:|#)[\w.-]+\.(js|css)"', src), f
        pid = f[:-5]
        pages[mid + '/' + pid] = src
        if pid == 'index':
            m = re.search(r'<p class="lead">(.*?)</p>', src, re.S)
            lead = re.sub('<[^>]+>', '', m.group(1)).strip() if m else ''
            continue
        num = re.search(r'<p class="eyebrow">([\d.]+) · ([^<]*)', src)
        h1 = re.search(r'<h1>([^<]*)', src).group(1)
        labs.append({'id': pid, 'num': num.group(1), 'topic': html.unescape(num.group(2)), 'title': html.unescape(h1)})
    labs.sort(key=lambda x: numkey(x['num']))
    modules.append({'id': mid, 'label': label, 'title': title, 'lead': html.unescape(lead), 'labs': labs})

data = json.dumps({'assets': assets, 'pages': pages, 'modules': modules}, ensure_ascii=False).replace('</', '<\\/')
shell = open(os.path.join(os.path.dirname(__file__), 'shell.html'), encoding='utf-8').read()
out = shell.replace('/*DATA*/', data)
dst = os.path.join(os.path.dirname(__file__), '..', 'ai-playground.html')
open(dst, 'w', encoding='utf-8').write(out)
print('pages', len(pages), 'assets', len(assets), 'bytes', len(out.encode()))
