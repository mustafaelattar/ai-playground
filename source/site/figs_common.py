"""Shared style and helpers for the lecture figures (matplotlib -> SVG)."""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle, Rectangle, Ellipse, Polygon

INK, MUTED, LINE = '#141b24', '#566376', '#d8dee7'
C0, C1, C2, ACC, BAD, OK = '#127c90', '#d4621a', '#7a4dd0', '#2c56c9', '#c8323c', '#1f8a4c'
PAL = [C0, C1, C2, ACC]
plt.rcParams.update({
    'font.family': 'DejaVu Sans', 'font.size': 10, 'axes.edgecolor': MUTED, 'axes.labelcolor': INK,
    'axes.titlesize': 11, 'axes.titleweight': 'bold', 'axes.titlecolor': INK, 'axes.titlepad': 8,
    'xtick.color': MUTED, 'ytick.color': MUTED, 'axes.spines.top': False, 'axes.spines.right': False,
    'axes.grid': True, 'grid.color': '#eceff4', 'grid.linewidth': .8, 'legend.frameon': False,
    'legend.fontsize': 9, 'svg.fonttype': 'path', 'figure.facecolor': 'white', 'axes.facecolor': 'white',
    'lines.linewidth': 2, 'savefig.bbox': 'tight', 'savefig.pad_inches': .08,
})
RNG = lambda s=0: np.random.default_rng(s)
FIGS = {}

def fig(key, caption):
    """Register a figure builder: key is 'mN/lab-id'."""
    def deco(fn):
        FIGS[key] = (fn, caption); return fn
    return deco

def axes(n=1, w=7.4, h=3.1, **kw):
    f, ax = plt.subplots(1, n, figsize=(w, h), **kw)
    return f, ax

def clean(ax, grid=False):
    ax.set_xticks([]); ax.set_yticks([]); ax.grid(grid)
    for s in ax.spines.values(): s.set_visible(False)

def box(ax, x, y, w, h, text='', fc='#eef2fb', ec=ACC, fs=9.5, tc=INK, r=.06, lw=1.4, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f'round,pad=0,rounding_size={r}', fc=fc, ec=ec, lw=lw))
    if text: ax.text(x + w / 2, y + h / 2, text, ha='center', va='center', fontsize=fs, color=tc, weight='bold' if bold else 'normal')

def arrow(ax, a, b, c=MUTED, lw=1.4, ms=12, ls='-', rad=0):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle='-|>', mutation_scale=ms, color=c, lw=lw, linestyle=ls,
                                 connectionstyle=f'arc3,rad={rad}', shrinkA=2, shrinkB=2))

def blobs(n, centres, sd, seed=0):
    r = RNG(seed); X, y = [], []
    for k, c in enumerate(centres):
        X.append(r.normal(c, sd[k] if np.ndim(sd) else sd, (n, 2))); y += [k] * n
    return np.vstack(X), np.array(y)

def moons(n=100, noise=.1, seed=0):
    r = RNG(seed); t = r.uniform(0, np.pi, n)
    a = np.c_[np.cos(t), np.sin(t)]; b = np.c_[1 - np.cos(t), .5 - np.sin(t)]
    X = np.vstack([a, b]) + r.normal(0, noise, (2 * n, 2)); return X, np.r_[np.zeros(n), np.ones(n)].astype(int)

def ring(n=100, seed=0):
    r = RNG(seed); t = r.uniform(0, 2 * np.pi, 2 * n)
    rad = np.r_[r.uniform(0, .45, n), r.uniform(.8, 1.1, n)]
    return np.c_[rad * np.cos(t), rad * np.sin(t)], np.r_[np.zeros(n), np.ones(n)].astype(int)

def regions(ax, predict, X, y, lim=None, res=200, alpha=.18, cols=(C0, C1, C2)):
    from matplotlib.colors import ListedColormap
    lo = X.min(0) - .3 if lim is None else np.array(lim[0]); hi = X.max(0) + .3 if lim is None else np.array(lim[1])
    gx, gy = np.meshgrid(np.linspace(lo[0], hi[0], res), np.linspace(lo[1], hi[1], res))
    Z = predict(np.c_[gx.ravel(), gy.ravel()]).reshape(gx.shape)
    k = int(max(Z.max(), y.max())) + 1
    ax.contourf(gx, gy, Z, levels=np.arange(-.5, k), colors=cols[:k], alpha=alpha)
    for c in range(k): ax.scatter(*X[y == c].T, s=14, c=cols[c], edgecolors='white', linewidths=.4, zorder=3)
    ax.set_xlim(lo[0], hi[0]); ax.set_ylim(lo[1], hi[1])

def ellipse(ax, mu, cov, c, k=2, **kw):
    vals, vecs = np.linalg.eigh(cov); ang = np.degrees(np.arctan2(vecs[1, 1], vecs[0, 1]))
    for s in range(1, k + 1):
        ax.add_patch(Ellipse(mu, 2 * s * np.sqrt(vals[1]), 2 * s * np.sqrt(vals[0]), angle=ang, fc='none', ec=c, lw=1.6, alpha=1 / s, **kw))

def grid_cells(ax, M, x0, y0, s=1, cmap='Greys', vmin=None, vmax=None, fmt='{:g}', fs=8, show=True, hl=None, tc=None):
    M = np.asarray(M, float); n, m = M.shape
    vmin = M.min() if vmin is None else vmin; vmax = M.max() if vmax is None else vmax
    cm = plt.get_cmap(cmap)
    for i in range(n):
        for j in range(m):
            v = (M[i, j] - vmin) / (vmax - vmin + 1e-9)
            ax.add_patch(Rectangle((x0 + j * s, y0 + (n - 1 - i) * s), s, s, fc=cm(.08 + .8 * v), ec='white', lw=1))
            if show:
                col = tc or ('white' if v > .55 else INK)
                ax.text(x0 + (j + .5) * s, y0 + (n - 1 - i + .5) * s, fmt.format(M[i, j]), ha='center', va='center', fontsize=fs, color=col)
    if hl:
        (i, j, h, w), c = hl
        ax.add_patch(Rectangle((x0 + j * s, y0 + (n - i - h) * s), w * s, h * s, fc='none', ec=c, lw=2.4))

def save(f, path):
    f.savefig(path, format='svg'); plt.close(f)
