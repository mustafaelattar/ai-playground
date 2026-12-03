import sys, os, shutil, zipfile
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
ENG = os.path.join(ROOT, 'engine'); sys.path.insert(0, ENG); sys.path.insert(0, HERE)
from build_common import build
from make_index_common import page
from pages_a import PAGES as A
from pages_b import PAGES as B
from pages_c import PAGES as C
N = 4; BACK = 'Module 4: Convolutional networks and computer vision'
ASSETS = ['lab.css', 'lab.js', 'lab2.js', 'cnn.js', 'labkit.js']
SCRIPTS = ['lab.js', 'lab2.js', 'cnn.js', 'labkit.js']
PAGES = A + B + C
OUT = os.path.join(ROOT, f'module{N}'); LOC = os.path.join(ROOT, f'module{N}-local', f'module{N}')
for d in (OUT, LOC): os.makedirs(d, exist_ok=True)
build(OUT, PAGES, BACK, SCRIPTS)

HERO = r'''    // Decorative hero: a pixel grid, a 3x3 filter sliding over it, and the smaller feature map it makes.
    let s = 9; const r = () => { s = (s * 16807) % 2147483647; return s / 2147483647; };
    for (let y = 0; y < 8; y++) for (let x = 0; x < 8; x++) { const v = Math.max(0, 1 - Math.hypot(x - 3.5, y - 3.5) / 4.2) * 0.8 + r() * 0.2; ctx.fillStyle = ink; ctx.globalAlpha = 0.08 + 0.75 * v; ctx.fillRect(30 + x * 30, 60 + y * 30, 28, 28); }
    ctx.globalAlpha = 1; ctx.strokeStyle = acc; ctx.lineWidth = 4; ctx.strokeRect(118, 118, 92, 92);
    ctx.strokeStyle = acc; ctx.lineWidth = 2; ctx.setLineDash([6, 5]); ctx.beginPath(); ctx.moveTo(210, 118); ctx.lineTo(330, 175); ctx.moveTo(210, 210); ctx.lineTo(330, 205); ctx.stroke(); ctx.setLineDash([]);
    for (let y = 0; y < 4; y++) for (let x = 0; x < 4; x++) { const v = r(); ctx.fillStyle = v > 0.5 ? col(1) : acc; ctx.globalAlpha = 0.25 + 0.7 * v; ctx.fillRect(300 + x * 30, 145 + y * 30, 28, 28); }
    ctx.globalAlpha = 1; ctx.strokeStyle = ink; ctx.lineWidth = 3; ctx.strokeRect(330, 175, 30, 30);
    [[0.7, 'cat'], [0.2, 'dog'], [0.1, 'car']].forEach(([p, n], i) => { ctx.fillStyle = i ? line : col(1); ctx.fillRect(300, 330 + i * 28, 120 * p, 18); ctx.fillStyle = ink; ctx.font = '15px "IBM Plex Sans", sans-serif'; ctx.fillText(n, 250, 345 + i * 28); });'''

P = {p['id']: p for p in PAGES}
def c(id, tag, desc, knobs): return (id, P[id]['num'], tag, P[id].get('short', P[id]['name']), desc, knobs)
html = page('Computer Vision Lab', 'AI Playground · Module 4 of 12', 'Convolutional networks and computer vision',
  'Ten hands-on labs on how machines see: pictures as grids of numbers, filters that find edges, small CNNs you train in your browser and test with your own drawings, then detection, segmentation, explanations and attacks.',
  [('Pick the pictures', 'Draw your own, or use generated digits, shapes, cluttered scenes and street views.'),
   ('Set the network', 'Filters, kernel size, pooling, depth, skip links, learning rate, thresholds and attack strength.'),
   ('Train, test and look inside', 'Train in a few seconds, check accuracy on unseen pictures, and look at feature maps, heatmaps and boxes.')],
  [('Pictures and filters', 'What a computer actually stores, and the one operation every CNN is built on.', [
     c('image-grid', 'Core', 'Zoom into a picture until it is just numbers. Draw on it and change the resolution and colour channels.', 'resolution, channels, brush'),
     c('convolution', 'Core', 'Slide a 3 × 3 filter over a picture. Edit the nine numbers and watch edges, blur and sharpening appear.', 'kernel, preset, ReLU'),
     c('pooling', 'Core', 'Shrink a feature map with max or average pooling, one window at a time.', 'max or average, window, stride')]),
   ('Training CNNs', 'Stack filters into networks, go deeper, and reuse what a network already knows.', [
     c('cnn', 'Core', 'Train a small CNN on digits or shapes, then test it on your own drawing and see its feature maps.', 'filters, kernel size, epochs'),
     c('deep-cnn', 'Plus', 'Train a deep plain network and a ResNet side by side and watch the gradients fade or survive.', 'depth, width, learning rate'),
     c('transfer-learning', 'Plus', 'Reuse a digit network for a new task with only a few examples, and compare with starting from scratch.', 'frozen layers, examples, epochs')]),
   ('Beyond one label', 'Find many objects, label every pixel, explain a decision, and break it.', [
     c('object-detection', 'Plus', 'Grid-based boxes, confidence thresholds and non-max suppression, with precision and recall.', 'threshold, NMS, IoU'),
     c('segmentation', 'Stretch', 'A tiny U-Net labels every pixel of a street scene. Remove the skip links and see edges blur.', 'architecture, filters, epochs'),
     c('saliency', 'Plus', 'Gradient maps, Grad-CAM and occlusion show where the network was looking.', 'method, patch size'),
     c('adversarial', 'Stretch', 'Change pixels by a hair and flip the answer. Compare FGSM, iterative attacks and random noise.', 'ε, attack, target')])],
  '4.1 to 4.4 in order, then any of the rest. Module 3 (MLPs and backpropagation) helps before 4.4.', HERO)
open(os.path.join(OUT, 'index.html'), 'w').write(html)
for a in ASSETS: shutil.copy(os.path.join(ENG, a), OUT)
for f in os.listdir(OUT):
    if f.endswith(('.html', '.css', '.js')): shutil.copy(os.path.join(OUT, f), LOC)
z = os.path.join(ROOT, f'module{N}-local', f'module{N}.zip')
with zipfile.ZipFile(z, 'w', zipfile.ZIP_DEFLATED) as zf:
    for f in sorted(os.listdir(LOC)): zf.write(os.path.join(LOC, f), f'module{N}/{f}')
print('done', len(PAGES), 'pages')
