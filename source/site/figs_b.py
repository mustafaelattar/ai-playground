"""Figures for Modules 3-5: diagrams of the architectures plus computed curves."""
from figs_common import *

def canvas(w=7.6, h=3.0, xl=(0, 10), yl=(0, 4)):
    f, ax = plt.subplots(figsize=(w, h)); clean(ax); ax.set_xlim(*xl); ax.set_ylim(*yl); ax.set_aspect('equal'); return f, ax

def neuron_net(ax, sizes, x0=0, x1=10, y0=.3, y1=3.7, labels=None, weights=None, r=.22, cols=None):
    xs = np.linspace(x0, x1, len(sizes)); P = []
    for i, n in enumerate(sizes):
        ys = np.linspace(y1, y0, n + 2)[1:-1] if n > 1 else [(y0 + y1) / 2]; P.append([(xs[i], y) for y in ys])
    rng = RNG(3)
    for i in range(len(sizes) - 1):
        for a in P[i]:
            for b in P[i + 1]:
                w = rng.normal() if weights is None else weights
                ax.plot([a[0], b[0]], [a[1], b[1]], c=ACC if w > 0 else C1, lw=.4 + 1.6 * min(abs(w), 1.5) / 1.5, alpha=.55, zorder=1)
    for i, L in enumerate(P):
        for (x, y) in L: ax.add_patch(Circle((x, y), r, fc=(cols[i] if cols else '#ffffff'), ec=INK, lw=1.2, zorder=3))
        if labels: ax.text(xs[i], y0 - .35, labels[i], ha='center', fontsize=9, color=MUTED)
    return P

# ---------------- Module 3 ----------------
@fig('m3/perceptron', 'Left: one neuron multiplies each input by a weight, adds a bias and applies a step. Right: XOR, where the diagonal corners share a class; no single straight line can split them, so one perceptron never stops making mistakes.')
def _():
    f = plt.figure(figsize=(8.4, 3.0)); a = f.add_axes([0, 0, .58, 1]); b = f.add_axes([.66, .14, .32, .78])
    clean(a); a.set_xlim(0, 10); a.set_ylim(0, 4); a.set_aspect('equal')
    for y, t in [(3.2, 'x₁'), (2.0, 'x₂'), (.8, '1')]:
        a.add_patch(Circle((1, y), .35, fc='#eef2fb', ec=ACC)); a.text(1, y, t, ha='center', va='center')
        arrow(a, (1.38, y), (4.3, 2.0), c=MUTED); a.text(2.7, (y + 2) / 2 + .18, {'x₁': 'w₁', 'x₂': 'w₂', '1': 'b'}[t], color=C1, fontsize=10)
    a.add_patch(Circle((4.9, 2), .6, fc='#fff3e6', ec=C1, lw=1.6)); a.text(4.9, 2, 'Σ', ha='center', va='center', fontsize=16)
    arrow(a, (5.55, 2), (6.6, 2)); box(a, 6.6, 1.45, 1.4, 1.1, '', fc='white', ec=INK)
    a.plot([6.8, 7.3, 7.3, 7.8], [1.7, 1.7, 2.3, 2.3], c=INK, lw=1.6); arrow(a, (8.05, 2), (9.1, 2)); a.text(9.3, 2, 'ŷ', va='center', fontsize=13)
    a.text(4.9, .9, 'z = w₁x₁ + w₂x₂ + b', ha='center', fontsize=9.5, color=MUTED); a.text(7.3, .95, 'step', ha='center', fontsize=9, color=MUTED)
    pts = [(0, 0, 0), (1, 1, 0), (0, 1, 1), (1, 0, 1)]
    for x, y, c in pts: b.scatter(x, y, s=160, c=[C0, C1][c], edgecolors=INK, zorder=3)
    for t in np.linspace(-.4, 1.4, 4): b.plot([-.5, 1.5], [1.5 - t, -.5 - t + 1.0], c=MUTED, ls=':', lw=1)
    b.set_xlim(-.5, 1.5); b.set_ylim(-.5, 1.5); b.set_xticks([0, 1]); b.set_yticks([0, 1]); b.set_xlabel('x₁'); b.set_ylabel('x₂'); b.set_title('XOR: no line works')
    return f

@fig('m3/activations', 'Four activation functions (solid) and their slopes (dashed). Sigmoid and tanh flatten out for large |z|, so their slopes, the learning signal, fall to almost zero; ReLU keeps a slope of 1 for every positive z.')
def _():
    z = np.linspace(-5, 5, 400); s = 1 / (1 + np.exp(-z))
    fs = [('sigmoid', s, s * (1 - s)), ('tanh', np.tanh(z), 1 - np.tanh(z) ** 2), ('ReLU', np.maximum(0, z), (z > 0).astype(float)), ('step', (z > 0).astype(float), np.zeros_like(z))]
    f, ax = axes(4, 9.4, 2.5, sharey=True)
    for a, (n, v, d) in zip(ax, fs):
        a.plot(z, v, c=ACC, label='f(z)'); a.plot(z, d, '--', c=C1, label="f′(z)"); a.set_title(n); a.set_ylim(-1.2, 2.2); a.set_xlabel('z')
    ax[0].legend(loc='upper left')
    return f

@fig('m3/mlp', 'A multi-layer perceptron with 2 inputs, two hidden layers of 5 neurons and 3 outputs. Every line is a weight (blue positive, orange negative, thicker means larger). Each hidden layer re-describes the data for the next one.')
def _():
    f, ax = canvas(7.6, 3.4, (-1, 11), (-.6, 4.2))
    neuron_net(ax, [2, 5, 5, 3], labels=['input x', 'hidden 1 (ReLU)', 'hidden 2 (ReLU)', 'softmax output'], cols=['#eef2fb', 'white', 'white', '#fff3e6'])
    return f

@fig('m3/backprop', 'One neuron in the middle of a network. The forward pass (top, blue) sends activations right; the backward pass (bottom, orange) sends error signals δ left. Each weight’s gradient is the activation coming in times the δ of the neuron it feeds.')
def _():
    f, ax = canvas(8.4, 3.2, (0, 12), (0, 4.4))
    nodes = [(1.2, 2.2, 'a₀ = 0.8'), (5, 2.2, 'z = 1.2\na = 1.2'), (8.8, 2.2, 'p = 0.7')]
    for x, y, t in nodes: ax.add_patch(Circle((x, y), .75, fc='white', ec=INK, lw=1.4)); ax.text(x, y, t, ha='center', va='center', fontsize=9)
    ax.text(11.0, 2.2, 'loss\n−log p', ha='center', va='center', fontsize=9.5, color=INK)
    for (x1, x2, w) in [(1.95, 4.25, 'u'), (5.75, 8.05, 'w = 0.5')]:
        arrow(ax, (x1, 2.75), (x2, 2.75), c=ACC, lw=2); ax.text((x1 + x2) / 2, 3.0, w, ha='center', color=ACC, fontsize=9.5)
        arrow(ax, (x2, 1.65), (x1, 1.65), c=C1, lw=2)
    arrow(ax, (9.55, 2.2), (10.4, 2.2), c=MUTED)
    ax.text(3.1, 1.15, 'δ_hid = 1 × 0.5 × (−0.3) = −0.15', ha='center', color=C1, fontsize=9)
    ax.text(6.9, 1.15, 'δ_out = p − y = −0.3', ha='center', color=C1, fontsize=9)
    ax.text(3.1, .55, '∂L/∂u = 0.8 × (−0.15) = −0.12', ha='center', color=INK, fontsize=9)
    ax.text(6.9, .55, '∂L/∂w = 1.2 × (−0.3) = −0.36', ha='center', color=INK, fontsize=9)
    ax.text(6, 4.0, 'forward: values →', ha='center', color=ACC, fontsize=10, weight='bold'); ax.text(6, 3.55, '← backward: errors', ha='center', color=C1, fontsize=10, weight='bold')
    return f

@fig('m3/optimizers', 'Four optimisers race down the same stretched valley from the same start, 60 steps each. SGD crawls along the flat direction, momentum overshoots then settles, RMSprop and Adam rescale each direction and head straight for the minimum.')
def _():
    H = np.array([[.12, 0], [0, 2.0]]); g = lambda w: H @ w
    W1, W2 = np.meshgrid(np.linspace(-5, 1.5, 200), np.linspace(-2.2, 2.2, 200)); Z = .5 * (H[0, 0] * W1 ** 2 + H[1, 1] * W2 ** 2)
    f, ax = axes(1, 7.2, 3.1)
    ax.contour(W1, W2, Z, levels=np.geomspace(.005, 6, 14), colors=LINE); ax.contourf(W1, W2, Z, levels=np.geomspace(.005, 6, 14), cmap='Blues_r', alpha=.22)
    st = np.array([-4.5, 1.8])
    def run(kind, lr):
        w = st.copy(); v = np.zeros(2); s = np.zeros(2); m = np.zeros(2); P = [w.copy()]
        for t in range(1, 61):
            gr = g(w)
            if kind == 'SGD': w = w - lr * gr
            elif kind == 'Momentum': v = .9 * v + gr; w = w - lr * v
            elif kind == 'RMSprop': s = .9 * s + .1 * gr ** 2; w = w - lr * gr / (np.sqrt(s) + 1e-8)
            else: m = .9 * m + .1 * gr; s = .999 * s + .001 * gr ** 2; w = w - lr * (m / (1 - .9 ** t)) / (np.sqrt(s / (1 - .999 ** t)) + 1e-8)
            P.append(w.copy())
        return np.array(P)
    for k, lr, c in [('SGD', .45, MUTED), ('Momentum', .08, C2), ('RMSprop', .08, C0), ('Adam', .15, C1)]:
        P = run(k, lr); ax.plot(*P.T, '-o', ms=2, lw=1.4, c=c, label=k)
    ax.scatter(0, 0, marker='*', s=150, c=INK, zorder=5); ax.scatter(*st, c=INK, s=30, zorder=5)
    ax.set_xlabel('weight 1 (flat direction)'); ax.set_ylabel('weight 2 (steep)'); ax.legend(loc='lower left', ncol=2)
    return f

@fig('m3/regularisation', 'A network trained on noisy labels. Training loss falls forever; validation loss falls, then rises as the network starts memorising noise. Early stopping keeps the weights from the lowest validation point. L2 and dropout flatten the rise.')
def _():
    e = np.arange(1, 201); tr = .65 * np.exp(-e / 35) + .05 + .03 * np.exp(-e / 200)
    val = .55 * np.exp(-e / 30) + .2 + .0016 * np.maximum(e - 40, 0) ** 1.05; reg = .55 * np.exp(-e / 32) + .22 + .00025 * np.maximum(e - 40, 0)
    f, ax = axes(1, 6.6, 3.0)
    ax.plot(e, tr, c=C0, label='training loss'); ax.plot(e, val, c=C1, label='validation loss (no regularisation)'); ax.plot(e, reg, c=C2, ls='--', label='validation loss with L2 + dropout')
    k = val.argmin(); ax.axvline(e[k], c=INK, ls=':', lw=1.2); ax.scatter(e[k], val[k], c=INK, zorder=5); ax.text(e[k] + 3, .72, f'early stop\n(epoch {e[k]})', fontsize=9)
    ax.set_xlabel('epoch'); ax.set_ylabel('loss'); ax.legend(loc='upper right'); ax.set_ylim(0, .9)
    return f

@fig('m3/deep-networks', 'Size of the error signal reaching each layer of an 8-layer network (log scale), computed by passing a gradient backwards through random layers. With sigmoid it shrinks about tenfold per layer; with ReLU and He initialisation it stays roughly the same size.')
def _():
    r = RNG(4); n = 64; L = 8
    def back(act, init):
        a = r.normal(0, 1, (256, n)); Ws, Zs = [], []
        for _ in range(L):
            W = r.normal(0, init(n), (n, n)); z = a @ W; Ws.append(W); Zs.append(z)
            a = 1 / (1 + np.exp(-z)) if act == 'sig' else np.maximum(0, z)
        g = r.normal(0, 1, a.shape); sizes = []
        for W, z in zip(Ws[::-1], Zs[::-1]):
            d = (1 / (1 + np.exp(-z))) * (1 - 1 / (1 + np.exp(-z))) if act == 'sig' else (z > 0).astype(float)
            g = (g * d) @ W.T; sizes.append(np.sqrt((g ** 2).mean()))
        return sizes[::-1]
    s1 = back('sig', lambda n: np.sqrt(1 / n)); s2 = back('relu', lambda n: np.sqrt(2 / n))
    f, ax = axes(1, 6.6, 3.0); x = np.arange(1, L + 1)
    ax.bar(x - .2, s1, .4, color=C1, label='sigmoid, standard init'); ax.bar(x + .2, s2, .4, color=C0, label='ReLU, He init')
    ax.set_yscale('log'); ax.set_xlabel('layer (1 = first, 8 = next to the output)'); ax.set_ylabel('gradient size'); ax.legend(loc='lower center', bbox_to_anchor=(.5, 1.0), ncol=2); ax.set_ylim(top=3); ax.set_xticks(x)
    return f

# ---------------- Module 4 ----------------
DIGIT = np.array([[0, 0, 0, 0, 0, 0, 0, 0], [0, 0, 120, 240, 250, 90, 0, 0], [0, 0, 30, 10, 200, 160, 0, 0], [0, 0, 0, 60, 230, 60, 0, 0],
                  [0, 0, 0, 0, 140, 210, 0, 0], [0, 0, 20, 0, 60, 230, 0, 0], [0, 0, 190, 250, 240, 110, 0, 0], [0, 0, 0, 0, 0, 0, 0, 0]])

@fig('m4/image-grid', 'A handwritten 3 at 8 × 8 pixels. To us it is a digit (left); to the computer it is 64 numbers from 0 (black) to 255 (white) (right). A colour picture stores three such grids, one each for red, green and blue.')
def _():
    f, (a, b) = axes(2, 7.4, 3.4)
    a.imshow(DIGIT, cmap='gray', vmin=0, vmax=255); a.set_xticks([]); a.set_yticks([]); a.set_title('what we see')
    clean(b); b.set_xlim(0, 8); b.set_ylim(0, 8); b.set_aspect('equal'); grid_cells(b, DIGIT, 0, 0, cmap='gray', vmin=0, vmax=255, fmt='{:.0f}', fs=7.5); b.set_title('what the computer gets')
    return f

def conv2(img, K):
    n, m = img.shape; out = np.zeros((n - 2, m - 2))
    for i in range(n - 2):
        for j in range(m - 2): out[i, j] = (img[i:i + 3, j:j + 3] * K).sum()
    return out

@fig('m4/convolution', 'A 3 × 3 vertical-edge kernel slides over a picture of a bright square. At each position the nine products are added into one output number. The output is large and positive on the left edge (dark to light), negative on the right edge, and zero on flat areas.')
def _():
    img = np.zeros((10, 10)); img[2:8, 3:8] = 9; K = np.array([[-1, 0, 1]] * 3); out = conv2(img, K)
    f, ax = axes(3, 9.4, 3.2, gridspec_kw={'width_ratios': [10, 4, 8]})
    for a in ax: clean(a); a.set_aspect('equal')
    ax[0].set_xlim(0, 10); ax[0].set_ylim(0, 10); grid_cells(ax[0], img, 0, 0, cmap='Greys_r', fmt='{:.0f}', fs=7, hl=((1, 2, 3, 3), C1), tc='#8a94a3'); ax[0].set_title('input')
    ax[1].set_xlim(-.5, 3.5); ax[1].set_ylim(-3, 6); grid_cells(ax[1], K, 0, 1.5, cmap='coolwarm', vmin=-1, vmax=1, fmt='{:+.0f}', fs=10); ax[1].set_title('kernel'); ax[1].text(1.5, .6, '×  then  sum', ha='center', color=MUTED, fontsize=9)
    ax[2].set_xlim(0, 8); ax[2].set_ylim(0, 8); grid_cells(ax[2], out, 0, 0, cmap='coolwarm', vmin=-27, vmax=27, fmt='{:.0f}', fs=7, hl=((1, 2, 1, 1), C1)); ax[2].set_title('feature map')
    return f

@fig('m4/pooling', 'Max pooling with a 2 × 2 window and stride 2: each coloured window is replaced by its largest number, so the 4 × 4 map becomes 2 × 2 and keeps the strongest response in each region.')
def _():
    M = np.array([[1, 5, 0, 2], [3, 2, 1, 1], [0, 0, 7, 4], [1, 6, 3, 2]]); f, ax = canvas(6.4, 2.7, (-.3, 9), (-.4, 4.4))
    cols = [[C0, C1], [C2, ACC]]
    for i in range(4):
        for j in range(4):
            c = cols[i // 2][j // 2]; ax.add_patch(Rectangle((j, 3 - i), 1, 1, fc=c, alpha=.18 + .5 * (M[i, j] == M[i // 2 * 2:i // 2 * 2 + 2, j // 2 * 2:j // 2 * 2 + 2].max()), ec='white', lw=2))
            ax.text(j + .5, 3.5 - i, str(M[i, j]), ha='center', va='center', fontsize=11)
    arrow(ax, (4.3, 2), (5.6, 2), c=INK, lw=2); ax.text(4.95, 2.3, 'max', ha='center', fontsize=10)
    P = M.reshape(2, 2, 2, 2).max((1, 3))
    for i in range(2):
        for j in range(2):
            ax.add_patch(Rectangle((6 + j * 1.2, 2.2 - i * 1.2), 1.2, 1.2, fc=cols[i][j], alpha=.6, ec='white', lw=2)); ax.text(6.6 + j * 1.2, 2.8 - i * 1.2, str(P[i, j]), ha='center', va='center', fontsize=13, weight='bold')
    ax.text(2, -.3, '4 × 4 feature map', ha='center', color=MUTED, fontsize=9); ax.text(7.2, .55, '2 × 2', ha='center', color=MUTED, fontsize=9)
    return f

def blocks(ax, specs, y=1.8):
    x = 0
    for w, h, d, lab, c in specs:
        for k in range(d): ax.add_patch(Rectangle((x + k * .12, y - h / 2 + k * .12), w, h, fc=c, ec=INK, lw=.8, alpha=.9))
        ax.text(x + w / 2 + d * .06, y - h / 2 - .35, lab, ha='center', va='top', fontsize=8.5, color=MUTED)
        x += w + d * .12 + .55
    return x

@fig('m4/cnn', 'The small LeNet-style network from the lab. Each block is a stack of feature maps; convolution adds maps, pooling halves their size, and the final dense layer turns 256 numbers into 10 class probabilities.')
def _():
    f, ax = canvas(9.4, 2.9, (-.2, 13.5), (-.6, 3.6))
    x = blocks(ax, [(1.6, 1.6, 1, 'input\n16×16×1', '#ffffff'), (1.6, 1.6, 6, 'conv 3×3 + ReLU\n16×16×8', '#d8e3fa'), (.8, .8, 6, 'max pool\n8×8×8', '#d8e3fa'),
                    (.8, .8, 10, 'conv 3×3 + ReLU\n8×8×16', '#fde4cf'), (.4, .4, 10, 'max pool\n4×4×16', '#fde4cf'), (.25, 2.4, 1, 'flatten\n256', '#eef0f3')])
    for k in range(10): ax.add_patch(Circle((x + .2, 3.0 - k * .26), .1, fc='#e3f3ea', ec=OK, lw=1))
    ax.text(x + .2, -.15, 'softmax\n10 classes', ha='center', va='top', fontsize=8.5, color=MUTED)
    return f

@fig('m4/deep-cnn', 'Left: a residual block adds its input x back to its output, so the signal always has a shortcut. Right: gradient size reaching each layer of a 12-layer network if every layer scales it by 0.6, without and with skip connections (the identity path keeps it from vanishing).')
def _():
    f = plt.figure(figsize=(8.6, 3.0)); a = f.add_axes([0, 0, .42, 1]); b = f.add_axes([.52, .16, .46, .76])
    clean(a); a.set_xlim(0, 6); a.set_ylim(0, 5); a.set_aspect('equal')
    box(a, 1.6, 3.4, 2.4, .7, 'conv + ReLU', fc='#d8e3fa'); box(a, 1.6, 2.1, 2.4, .7, 'conv', fc='#d8e3fa')
    a.add_patch(Circle((2.8, 1.0), .35, fc='white', ec=INK)); a.text(2.8, 1.0, '+', ha='center', va='center', fontsize=14)
    arrow(a, (2.8, 4.8), (2.8, 4.12)); arrow(a, (2.8, 3.38), (2.8, 2.82)); arrow(a, (2.8, 2.08), (2.8, 1.37)); arrow(a, (2.8, .63), (2.8, .05))
    a.add_patch(FancyArrowPatch((2.8, 4.5), (3.12, 1.12), connectionstyle='arc3,rad=-.9', arrowstyle='-|>', mutation_scale=12, color=C1, lw=2))
    a.text(5.0, 2.8, 'skip: + x', color=C1, fontsize=10); a.text(2.8, 4.85, 'x', ha='center', va='bottom'); a.text(2.2, 0.1, 'F(x) + x', ha='right', fontsize=9.5)
    L = np.arange(1, 13); plain = .6 ** (12 - L); res = np.ones_like(L, float)
    b.semilogy(L, plain, '-o', c=MUTED, ms=4, label='plain network'); b.semilogy(L, res, '-o', c=C1, ms=4, label='ResNet (identity path)')
    b.set_xlabel('layer'); b.set_ylabel('gradient reaching it'); b.legend(loc='lower right')
    return f

@fig('m4/transfer-learning', 'Transfer learning. The convolution layers trained on many digits are frozen (grey, padlocked) and reused as a feature extractor. Only a new, small output layer (orange) is trained on the handful of examples from the new task.')
def _():
    f, ax = canvas(9.0, 2.8, (-.2, 13.5), (-.9, 3.4))
    x = blocks(ax, [(1.4, 1.4, 1, 'new picture', '#ffffff'), (1.4, 1.4, 6, 'conv 1 (frozen)', '#e4e7ec'), (.7, .7, 6, 'pool', '#e4e7ec'), (.7, .7, 10, 'conv 2 (frozen)', '#e4e7ec'), (.35, .35, 10, 'pool', '#e4e7ec'), (.25, 2.2, 1, '64 features', '#e4e7ec')])
    for k, t in enumerate(['star', 'heart']): ax.add_patch(Circle((x + .35, 2.2 - k * .8), .22, fc='#fde4cf', ec=C1, lw=1.4)); ax.text(x + .75, 2.2 - k * .8, t, va='center', fontsize=9)
    ax.text(x + .9, .9, 'new head\n(trained)', ha='center', va='top', fontsize=8.5, color=C1)
    ax.set_ylim(-.9, 4.0); ax.add_patch(FancyBboxPatch((1.9, 3.3), 6.0, .45, boxstyle='round,pad=0,rounding_size=.1', fc='#f4f5f7', ec=LINE)); ax.text(4.9, 3.52, 'pretrained on 600 digits: weights stay fixed', ha='center', va='center', fontsize=9, color=MUTED)
    return f

def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1])); I = ix * iy
    return I / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - I)

@fig('m4/object-detection', 'Left: IoU is the overlap area divided by the combined area; here 8 / 24 = 0.33. Middle: raw detector output, several boxes per object. Right: after a 0.5 threshold and non-max suppression (IoU limit 0.5), one box per object remains.')
def _():
    f, ax = axes(3, 9.4, 3.0)
    a = ax[0]; a.add_patch(Rectangle((0, 0), 4, 4, fc=C0, alpha=.25, ec=C0, lw=2)); a.add_patch(Rectangle((2, 0), 4, 4, fc=C1, alpha=.25, ec=C1, lw=2))
    a.add_patch(Rectangle((2, 0), 2, 4, fc='none', ec=INK, hatch='///', lw=0)); a.text(1, 4.3, 'A', color=C0, fontsize=11); a.text(5, 4.3, 'B', color=C1, fontsize=11)
    a.text(3, -.9, 'IoU = 8 / (16 + 16 − 8) = 0.33', ha='center', fontsize=9); a.set_xlim(-.5, 6.5); a.set_ylim(-1.3, 5); a.set_aspect('equal'); clean(a)
    r = RNG(5); objs = [(1, 1, 4, 5), (5.5, 2, 8.5, 4.5)]; cands = []
    for (x0, y0, x1, y1) in objs:
        for k in range(5): j = r.normal(0, .35, 4); cands.append(((x0 + j[0], y0 + j[1], x1 + j[2], y1 + j[3]), r.uniform(.35, .97)))
    cands.append(((3.5, 5.6, 5.5, 7), .3))
    for b_, t in [(ax[1], 'raw output'), (ax[2], 'after threshold + NMS')]:
        clean(b_); b_.set_xlim(0, 9.5); b_.set_ylim(0, 7.5); b_.set_aspect('equal'); b_.set_title(t); b_.add_patch(Rectangle((0, 0), 9.5, 7.5, fc='#f6f8fb', ec=LINE))
        for (x0, y0, x1, y1) in objs: b_.add_patch(Ellipse(((x0 + x1) / 2, (y0 + y1) / 2), (x1 - x0) * .8, (y1 - y0) * .8, fc=LINE, ec='none'))
    for bb, c in cands: ax[1].add_patch(Rectangle(bb[:2], bb[2] - bb[0], bb[3] - bb[1], fc='none', ec=C1, lw=1, alpha=.4 + .6 * c))
    keep = []
    for bb, c in sorted([x for x in cands if x[1] >= .5], key=lambda x: -x[1]):
        if all(iou(bb, k[0]) <= .5 for k in keep): keep.append((bb, c))
    for bb, c in keep: ax[2].add_patch(Rectangle(bb[:2], bb[2] - bb[0], bb[3] - bb[1], fc='none', ec=OK, lw=2.2)); ax[2].text(bb[0], bb[3] + .15, f'{c:.2f}', color=OK, fontsize=9)
    return f

@fig('m4/segmentation', 'The U-Net shape. The encoder (left) shrinks the picture to learn what is in it; the decoder (right) grows it back to one label per pixel. Skip links (orange) copy detailed early maps across so edges stay sharp.')
def _():
    f, ax = canvas(8.4, 3.4, (-.5, 12.5), (-.8, 4.6))
    enc = [(0, 3.2, 1.6), (1.8, 2.2, 1.1), (3.4, 1.4, .7)]; dec = [(9.6, 3.2, 1.6), (8.0, 2.2, 1.1), (6.6, 1.4, .7)]
    for (x, y, h), (xd, yd, hd) in zip(enc, dec):
        ax.add_patch(Rectangle((x, y - h / 2), .9, h, fc='#d8e3fa', ec=INK, lw=.8)); ax.add_patch(Rectangle((xd, yd - hd / 2), .9, hd, fc='#e3f3ea', ec=INK, lw=.8))
        arrow(ax, (x + .95, y + h / 2 - .1), (xd - .05, yd + hd / 2 - .1), c=C1, lw=1.6, ls='--')
    ax.add_patch(Rectangle((5.0, .2), .9, .45, fc='#fde4cf', ec=INK, lw=.8)); ax.text(5.45, -.15, 'bottleneck', ha='center', va='top', fontsize=8.5, color=MUTED)
    for a_, b_ in [((.45, 2.35), (2.25, 2.25)), ((2.25, 1.6), (3.85, 1.6)), ((3.85, 1.0), (5.2, .7)), ((5.7, .7), (7.05, 1.0)), ((7.05, 1.75), (8.45, 1.6)), ((8.45, 2.75), (10.05, 2.4))]:
        pass
    arrow(ax, (2.7, 1.2), (4.9, .45), c=INK); arrow(ax, (6.0, .45), (7.7, 1.2), c=INK)
    ax.text(1.8, -.4, 'encoder: conv + pool\n(what is there)', ha='center', fontsize=8.5, color=ACC); ax.text(9.2, -.4, 'decoder: upsample + conv\n(where it is)', ha='center', fontsize=8.5, color=OK)
    ax.text(5.45, 4.3, 'skip links copy detail across', ha='center', fontsize=9, color=C1)
    sky = np.zeros((8, 8)); sky[:3] = 0; sky[3:5] = 1; sky[5:] = 2; sky[4:6, 2:5] = 3
    from matplotlib.colors import ListedColormap
    ax.imshow(sky, cmap=ListedColormap(['#9cc7f0', '#8fd19e', '#b9bec7', '#e05d5d']), extent=(10.8, 12.4, 2.4, 4.0)); ax.text(11.6, 2.2, 'label per pixel', ha='center', va='top', fontsize=8.5, color=MUTED)
    return f

@fig('m4/saliency', 'Where did the model look? A toy detector scores how triangle-like the picture is. Left: the input, a triangle plus clutter. Right: occlusion map; each cell shows how much the score drops when that 3 × 3 patch is covered. The triangle lights up, the clutter does not.')
def _():
    n = 16; img = np.zeros((n, n))
    for i in range(6): img[4 + i, 4 - i // 2 + 2:4 + i // 2 + 3 + 2] = 1
    img[12:14, 12:14] = 1; img[2, 12:15] = 1
    T = img.copy(); T[12:14, 12:14] = 0; T[2, 12:15] = 0
    score = lambda x: (x * T).sum() / T.sum()
    occ = np.zeros((n, n)); base = score(img)
    for i in range(n):
        for j in range(n):
            x = img.copy(); x[max(0, i - 1):i + 2, max(0, j - 1):j + 2] = 0; occ[i, j] = base - score(x)
    f, (a, b) = axes(2, 6.6, 3.1)
    a.imshow(img, cmap='gray'); a.set_title('input'); b.imshow(img, cmap='gray'); im = b.imshow(occ, cmap='inferno', alpha=.75); b.set_title('occlusion: drop in score')
    for z in (a, b): z.set_xticks([]); z.set_yticks([])
    plt.colorbar(im, ax=b, fraction=.046)
    return f

@fig('m4/adversarial', 'Why tiny changes fool a network: for a linear score over 256 pixels, an FGSM change of size ε moves the score by ε·Σ|w|, growing fast, while random ±ε noise mostly cancels out. The dashed line is the score change needed to flip this decision.')
def _():
    r = RNG(6); w = r.normal(0, .25, 256); eps = np.linspace(0, .1, 50)
    rnd = [np.mean([abs(w @ (e * r.choice([-1, 1], 256))) for _ in range(200)]) for e in eps]
    f, ax = axes(1, 6.4, 3.0)
    ax.plot(eps, eps * np.abs(w).sum(), c=C1, label='FGSM (signs aligned with the gradient)'); ax.plot(eps, rnd, c=C0, label='random ±ε noise'); ax.axhline(2.0, c=INK, ls='--', lw=1)
    ax.text(.001, 2.1, 'margin of a confident prediction', fontsize=8.5); ax.set_xlabel('ε (largest change per pixel, 0–1 scale)'); ax.set_ylabel('change in class score'); ax.legend(loc='upper left')
    return f

# ---------------- Module 5 ----------------
@fig('m5/bag-of-words', 'Four short documents as TF-IDF vectors (darker = larger weight). Words that appear everywhere, like "the", get low weight; topical words stand out. Right: cosine similarity between the documents.')
def _():
    docs = ['the cat sat on the mat', 'the dog sat on the log', 'the goalkeeper saved the penalty', 'the striker scored the penalty']
    V = sorted({w for d in docs for w in d.split()}); N = len(docs)
    tf = np.array([[d.split().count(w) for w in V] for d in docs], float); df = (tf > 0).sum(0); X = tf * (np.log((1 + N) / (1 + df)) + 1)
    Xn = X / np.linalg.norm(X, axis=1, keepdims=True); S = Xn @ Xn.T
    f, (a, b) = axes(2, 9.2, 2.9, gridspec_kw={'width_ratios': [2.8, 1]})
    a.imshow(X, cmap='Blues', aspect='auto'); a.set_xticks(range(len(V))); a.set_xticklabels(V, rotation=50, ha='right', fontsize=8); a.set_yticks(range(N)); a.set_yticklabels([f'doc {i + 1}' for i in range(N)]); a.grid(False)
    for i in range(N):
        for j in range(len(V)):
            if X[i, j]: a.text(j, i, f'{X[i, j]:.1f}', ha='center', va='center', fontsize=7, color='white' if X[i, j] > 1.2 else INK)
    b.imshow(S, cmap='Oranges', vmin=0, vmax=1); b.grid(False); b.set_xticks(range(N)); b.set_yticks(range(N)); b.set_xticklabels(range(1, N + 1)); b.set_yticklabels(range(1, N + 1)); b.set_title('cosine')
    for i in range(N):
        for j in range(N): b.text(j, i, f'{S[i, j]:.2f}', ha='center', va='center', fontsize=8, color='white' if S[i, j] > .6 else INK)
    return f

def bpe(words, merges):
    corpus = {tuple(w) + ('▁',): c for w, c in words.items()}; hist = [sum(len(k) * c for k, c in corpus.items())]; learned = []
    for _ in range(merges):
        pairs = {}
        for k, c in corpus.items():
            for p in zip(k, k[1:]): pairs[p] = pairs.get(p, 0) + c
        if not pairs: break
        best = max(pairs, key=pairs.get); learned.append(best); new = {}
        for k, c in corpus.items():
            out, i = [], 0
            while i < len(k):
                if i < len(k) - 1 and (k[i], k[i + 1]) == best: out.append(k[i] + k[i + 1]); i += 2
                else: out.append(k[i]); i += 1
            new[tuple(out)] = c
        corpus = new; hist.append(sum(len(k) * c for k, c in corpus.items()))
    return learned, hist, corpus

@fig('m5/tokenization', 'Byte-pair encoding on a small corpus. Left: the total number of tokens drops quickly with the first merges (common pieces such as "est" and "low"), then slowly. Right: how the same words are split after 0, 4 and 10 merges.')
def _():
    words = {'low': 5, 'lower': 2, 'lowest': 2, 'newest': 6, 'widest': 3, 'new': 4, 'wider': 2}
    learned, hist, _ = bpe(words, 18)
    f, (a, b) = axes(2, 9.0, 3.0, gridspec_kw={'width_ratios': [1, 1.3]})
    a.plot(range(len(hist)), hist, '-o', c=ACC, ms=3); a.set_xlabel('merges'); a.set_ylabel('tokens in the corpus')
    clean(b); b.set_xlim(0, 10); b.set_ylim(0, 4.2)
    for row, m in enumerate([0, 4, 10]):
        _, _, corp = bpe(words, m); b.text(0, 3.6 - row * 1.3, f'{m} merges', fontsize=9, color=MUTED, weight='bold'); x = 2.4
        for w in ['lowest', 'newest', 'wider']:
            k = [k for k in corp if ''.join(k).rstrip('▁') == w][0]
            for t in k:
                wd = .22 + .17 * len(t); box(b, x, 3.35 - row * 1.3, wd, .5, t, fc='#eef2fb', ec=ACC, fs=8); x += wd + .05
            x += .35
    return f

@fig('m5/n-gram', 'A bigram model from the training text "the cat sat. the cat ran. the dog sat." Each arrow is a possible next word with its probability. Generating text means walking this graph; "the dog ran" is impossible because that arrow was never seen.')
def _():
    f, ax = canvas(8.2, 2.8, (0, 12), (0, 4))
    P = {'the': (1.2, 2), 'cat': (4.6, 3.1), 'dog': (4.6, .9), 'sat': (8.2, 3.1), 'ran': (8.2, .9), '.': (11, 2)}
    for w, (x, y) in P.items(): ax.add_patch(Circle((x, y), .55, fc='#eef2fb', ec=ACC, lw=1.4)); ax.text(x, y, w, ha='center', va='center', fontsize=10.5)
    E = [('the', 'cat', '2/3'), ('the', 'dog', '1/3'), ('cat', 'sat', '1/2'), ('cat', 'ran', '1/2'), ('dog', 'sat', '1'), ('sat', '.', '1'), ('ran', '.', '1')]
    for a_, b_, p in E:
        (x1, y1), (x2, y2) = P[a_], P[b_]; d = np.array([x2 - x1, y2 - y1]); d /= np.linalg.norm(d)
        arrow(ax, (x1 + .58 * d[0], y1 + .58 * d[1]), (x2 - .58 * d[0], y2 - .58 * d[1]), c=MUTED, lw=1.4)
        ax.text(x1 + .32 * (x2 - x1), y1 + .32 * (y2 - y1) + .22, p, ha='center', fontsize=9.5, color=C1, weight='bold')
    ax.plot([5.2, 7.6], [.9, .9], ls=':', c=BAD); ax.text(6.4, .12, 'dog → ran: never seen, P = 0', ha='center', fontsize=8.5, color=BAD)
    return f

@fig('m5/word-embeddings', 'Word vectors in two dimensions (toy values from the worked example). The offset from man to woman is nearly the same as from king to queen, so king − man + woman lands next to queen.')
def _():
    V = {'man': (1, 0), 'woman': (1, 1), 'king': (3, 0), 'queen': (3, 1.1), 'boy': (.3, -.6), 'girl': (.3, .45), 'apple': (-.4, 3), 'pear': (-.7, 2.6)}
    f, ax = axes(1, 7.4, 3.4)
    for w, (x, y) in V.items(): ax.scatter(x, y, s=40, c=C2 if w in ('apple', 'pear') else ACC, zorder=3); ax.text(x + .08, y + .1, w, fontsize=9.5)
    for a_, b_ in [('man', 'woman'), ('king', 'queen'), ('boy', 'girl')]: ax.annotate('', V[b_], V[a_], arrowprops=dict(arrowstyle='-|>', color=C1, lw=1.6))
    ax.annotate('', V['king'], V['man'], arrowprops=dict(arrowstyle='-|>', color=C0, lw=1.2, ls='--')); ax.annotate('', (3, 1), V['woman'], arrowprops=dict(arrowstyle='-|>', color=C0, lw=1.2, ls='--'))
    ax.scatter(3, 1, marker='x', s=70, c=INK, zorder=4); ax.text(3.08, .72, 'king − man + woman', fontsize=8.5, color=MUTED)
    ax.set_xlim(-1, 4.2); ax.set_ylim(-1, 3.5); ax.set_aspect('equal'); ax.set_xticks([]); ax.set_yticks([])
    return f

@fig('m5/rnn', 'An RNN unrolled over a sentence. The same cell (same weights) reads one word at a time and passes its hidden state h to the next step. The bars show how much of the first word survives in h at each step in the worked example: it halves every step.')
def _():
    f = plt.figure(figsize=(8.8, 3.0)); a = f.add_axes([0, 0, .66, 1]); b = f.add_axes([.73, .17, .26, .72])
    clean(a); a.set_xlim(-.6, 10.6); a.set_ylim(-.2, 4); a.set_aspect('equal')
    words = ['not', 'really', 'very', 'good']
    for i, w in enumerate(words):
        x = .4 + i * 2.6; box(a, x, 1.5, 1.4, 1.0, 'RNN', fc='#eef2fb'); a.text(x + .7, .55, w, ha='center', fontsize=10); arrow(a, (x + .7, .8), (x + .7, 1.48))
        a.text(x + .7, 3.0, f'h{i + 1}', ha='center', fontsize=10, color=ACC); arrow(a, (x + .7, 2.52), (x + .7, 2.9), c=ACC)
        if i < 3: arrow(a, (x + 1.42, 2.0), (x + 2.58, 2.0), c=C1, lw=2)
    a.text(5.2, 3.65, 'same weights W at every step', ha='center', fontsize=9, color=MUTED)
    h = [np.tanh(1)]; [h.append(np.tanh(.5 * h[-1])) for _ in range(5)]
    b.bar(range(1, 7), h, color=C1); b.set_xlabel('step'); b.set_title('memory of word 1', fontsize=10)
    return f

@fig('m5/lstm-gru', 'Left: inside an LSTM cell. The cell state c runs along the top like a conveyor belt; the forget gate f scales it and the input gate i adds new information. Right: how much of a memory survives over 10 steps with a forget gate of 0.98 versus a plain RNN factor of 0.5.')
def _():
    f = plt.figure(figsize=(8.8, 3.0)); a = f.add_axes([0, 0, .6, 1]); b = f.add_axes([.68, .17, .31, .72])
    clean(a); a.set_xlim(0, 10); a.set_ylim(0, 5); a.set_aspect('equal')
    a.add_patch(FancyBboxPatch((1.3, .5), 7.4, 3.6, boxstyle='round,pad=0,rounding_size=.3', fc='#f6f8fb', ec=LINE))
    arrow(a, (0, 3.6), (10, 3.6), c=C1, lw=3); a.text(.1, 3.85, 'c(t−1)', fontsize=9.5, color=C1); a.text(9.2, 3.85, 'c(t)', fontsize=9.5, color=C1)
    for x, t in [(3, '×'), (5.2, '+')]: a.add_patch(Circle((x, 3.6), .32, fc='white', ec=INK, zorder=4)); a.text(x, 3.6, t, ha='center', va='center', fontsize=13, zorder=5)
    for x, t in [(3, 'f'), (4.4, 'i'), (5.6, 'tanh'), (7.2, 'o')]: box(a, x - .45, 1.4, .9, .65, t, fc='#fde4cf' if t != 'tanh' else '#eef2fb', ec=C1 if t != 'tanh' else ACC, fs=10)
    arrow(a, (3, 2.08), (3, 3.27)); a.plot([4.4, 4.4, 5.2], [2.08, 2.75, 2.75], c=MUTED, lw=1.4); a.plot([5.6, 5.6], [2.08, 2.75], c=MUTED, lw=1.4); arrow(a, (5.2, 2.75), (5.2, 3.27))
    arrow(a, (0, 1.0), (2.2, 1.0)); a.text(.1, .55, '[x(t), h(t−1)]', fontsize=8.5, color=MUTED); a.plot([2.2, 7.2], [1.0, 1.0], c=MUTED, lw=1.2)
    for x in (3, 4.4, 5.6, 7.2): a.plot([x, x], [1.0, 1.38], c=MUTED, lw=1.2)
    arrow(a, (7.2, 2.08), (7.2, 2.6)); arrow(a, (7.6, 3.6), (8.4, 2.6), c=MUTED); arrow(a, (8.4, 2.4), (10, 1.2), c=ACC); a.text(9.0, .7, 'h(t)', color=ACC, fontsize=9.5)
    s = np.arange(0, 11); b.plot(s, .98 ** s, '-o', c=C1, ms=3, label='LSTM, f = 0.98'); b.plot(s, .5 ** s, '-o', c=MUTED, ms=3, label='plain RNN, × 0.5')
    b.set_xlabel('steps later'); b.set_ylabel('share remembered'); b.legend(loc='center right', fontsize=8)
    return f

@fig('m5/seq2seq', 'An encoder–decoder reversing "abcd". The encoder squeezes the whole input into one context vector (the bottleneck). The decoder starts from it and writes one letter at a time, feeding each letter back in as the next input.')
def _():
    f, ax = canvas(9.2, 3.0, (-.3, 15.3), (-.3, 4.4))
    for i, ch in enumerate('abcd'):
        x = .2 + i * 1.6; box(ax, x, 1.6, 1.1, .8, 'GRU', fc='#eef2fb'); ax.text(x + .55, .7, ch, ha='center', fontsize=12); arrow(ax, (x + .55, 1.0), (x + .55, 1.58))
        if i < 3: arrow(ax, (x + 1.12, 2.0), (x + 1.58, 2.0), c=ACC)
    ax.add_patch(FancyBboxPatch((6.7, 1.55), .8, .9, boxstyle='round,pad=0,rounding_size=.1', fc='#fde4cf', ec=C1, lw=1.6)); ax.text(7.1, 2.0, 'c', ha='center', va='center', fontsize=13, weight='bold')
    arrow(ax, (5.92, 2.0), (6.68, 2.0), c=ACC); ax.text(7.1, 1.2, 'context\nvector', ha='center', va='top', fontsize=8.5, color=C1)
    out = 'dcba'; prev = ['<s>', 'd', 'c', 'b']
    for i in range(4):
        x = 8.2 + i * 1.75; box(ax, x, 1.6, 1.1, .8, 'GRU', fc='#e3f3ea', ec=OK); ax.text(x + .55, .7, prev[i], ha='center', fontsize=10, color=MUTED); arrow(ax, (x + .55, 1.0), (x + .55, 1.58))
        ax.text(x + .55, 3.3, out[i], ha='center', fontsize=13, weight='bold', color=OK); arrow(ax, (x + .55, 2.42), (x + .55, 3.1), c=OK)
        if i < 3: arrow(ax, (x + 1.12, 2.0), (x + 1.73, 2.0), c=OK); arrow(ax, (x + .75, 3.3), (x + 2.15, 1.0), c=LINE, lw=1, rad=-.1)
    arrow(ax, (7.52, 2.0), (8.18, 2.0), c=C1)
    ax.text(2.6, 3.9, 'encoder reads', ha='center', fontsize=10, color=ACC, weight='bold'); ax.text(10.8, 3.95, 'decoder writes', ha='center', fontsize=10, color=OK, weight='bold')
    return f

@fig('m5/hmm', 'The Viterbi trellis for three days of umbrella observations. Each node holds the probability of the best path into that state; the bold arrows trace the winning path (rain, rain, dry for umbrella, umbrella, no umbrella).')
def _():
    em = {'R': [.9, .1], 'D': [.2, .8]}; tr = {('R', 'R'): .7, ('R', 'D'): .3, ('D', 'D'): .7, ('D', 'R'): .3}; obs = [0, 0, 1]
    v = [{'R': .5 * em['R'][0], 'D': .5 * em['D'][0]}]; back = [{}]
    for o in obs[1:]:
        cur, bk = {}, {}
        for s in 'RD':
            p, best = max((v[-1][q] * tr[(q, s)], q) for q in 'RD'); cur[s] = p * em[s][o]; bk[s] = best
        v.append(cur); back.append(bk)
    path = [max(v[-1], key=v[-1].get)]
    for t in range(len(obs) - 1, 0, -1): path.append(back[t][path[-1]])
    path = path[::-1]
    f, ax = canvas(8.0, 3.0, (-1.2, 11), (-.3, 4.5))
    pos = lambda t, s: (1 + t * 3.8, 3 if s == 'R' else 1)
    for t in range(1, 3):
        for s in 'RD':
            for q in 'RD':
                win = path[t] == s and path[t - 1] == q
                arrow(ax, (pos(t - 1, q)[0] + .7, pos(t - 1, q)[1]), (pos(t, s)[0] - .7, pos(t, s)[1]), c=C1 if win else LINE, lw=2.6 if win else 1)
    for t in range(3):
        for s in 'RD':
            x, y = pos(t, s); on = path[t] == s
            ax.add_patch(FancyBboxPatch((x - .7, y - .4), 1.4, .8, boxstyle='round,pad=0,rounding_size=.15', fc='#fde4cf' if on else 'white', ec=C1 if on else MUTED, lw=1.5))
            ax.text(x, y, f'{"rain" if s == "R" else "dry"}\n{v[t][s]:.3f}', ha='center', va='center', fontsize=8.5)
        ax.text(pos(t, 'R')[0], 4.15, ['day 1: umbrella', 'day 2: umbrella', 'day 3: no umbrella'][t], ha='center', fontsize=9.5, color=ACC)
    return f
