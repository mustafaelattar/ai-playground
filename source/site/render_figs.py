"""Render every lecture figure to notes/fig/<module>-<lab>.svg.  Usage: python3 source/site/render_figs.py [filter]"""
import os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from figs_common import FIGS, save
import figs_a, figs_b  # noqa: registers figures
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'notes', 'fig')
os.makedirs(OUT, exist_ok=True)
flt = sys.argv[1] if len(sys.argv) > 1 else ''
import json
json.dump({k: c for k, (_, c) in FIGS.items()}, open(os.path.join(OUT, 'captions.json'), 'w'), indent=0, ensure_ascii=False)
for key, (fn, cap) in FIGS.items():
    if flt not in key: continue
    t = time.time(); f = fn(); save(f, os.path.join(OUT, key.replace('/', '-') + '.svg'))
    print(f'{key:28s} {time.time() - t:5.1f}s')
