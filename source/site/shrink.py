"""Shrink raw lab screenshots (1440x900 PNG) to 960x600 JPEGs for the notes.
Usage: python3 source/site/shrink.py RAW_DIR notes/img"""
import os, sys
from PIL import Image
src, dst = sys.argv[1], sys.argv[2]
os.makedirs(dst, exist_ok=True)
for f in sorted(os.listdir(src)):
    if f.endswith('.png'):
        im = Image.open(os.path.join(src, f)).convert('RGB').resize((960, 600), Image.LANCZOS)
        im.save(os.path.join(dst, f[:-4] + '.jpg'), quality=74, optimize=True, progressive=True)
print('ok')
