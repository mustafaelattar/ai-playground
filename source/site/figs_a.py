"""Figures for Modules 0-2. Every curve is computed, not drawn by hand."""
from figs_common import *

# ---------------- Module 0 ----------------
@fig('m0/vectors', 'Left: a table of flowers becomes points; each row is a vector of measurements. Right: the unseen flower (star) is labelled by its nearest training point (dashed line).')
def _():
    X, y = blobs(25, [(1.5, .25), (4.3, 1.3), (5.6, 2.0)], [.18, .22, .25], 3)
    X[:, 1] = np.abs(X[:, 1])
    f, (a, b) = axes(2, gridspec_kw={'width_ratios': [1.15, 1.2]})
    clean(a); a.set_xlim(0, 1); a.set_ylim(0, 1)
    rows = [('petal len', 'petal wid', 'kind'), ('1.4', '0.2', 'setosa'), ('4.5', '1.5', 'versicolor'), ('5.8', '2.2', 'virginica'), ('4.9', '1.6', '?')]
    for i, r in enumerate(rows):
        for j, t in enumerate(r):
            a.text(.04 + j * .3, .88 - i * .17, t, fontsize=9, weight='bold' if i == 0 else 'normal', color=[INK, INK, C1 if i == 4 else MUTED][j] if i else INK)
    a.add_patch(Rectangle((.03, .14), .94, .12, fc='#fff3e6', ec=C1, lw=1))
    a.text(.5, .03, 'row  →  vector (4.9, 1.6)', ha='center', fontsize=9.5, color=C1)
    for c in range(3): b.scatter(*X[y == c].T, s=18, c=PAL[c], label=['setosa', 'versicolor', 'virginica'][c], edgecolors='white', lw=.4)
    q = np.array([4.9, 1.6]); d = np.linalg.norm(X - q, axis=1); n = d.argmin()
    b.plot([q[0], X[n, 0]], [q[1], X[n, 1]], '--', c=INK, lw=1.2); b.scatter(*q, marker='*', s=220, c=C1, edgecolors=INK, zorder=5)
    b.set_xlabel('petal length (cm)'); b.set_ylabel('petal width (cm)'); b.legend(loc='upper left')
    return f

@fig('m0/distance', 'All the points at distance 1 from the centre, for three distances (left), and the angle that cosine distance measures (right).')
def _():
    f, (a, b) = axes(2)
    t = np.linspace(0, 2 * np.pi, 400)
    a.plot(np.cos(t), np.sin(t), c=C0, label='Euclidean (circle)')
    a.plot([1, 0, -1, 0, 1], [0, 1, 0, -1, 0], c=C1, label='Manhattan (diamond)')
    a.plot([1, -1, -1, 1, 1], [1, 1, -1, -1, 1], c=C2, label='Chebyshev (square)')
    a.scatter([0], [0], c=INK, s=20); a.set_aspect('equal'); a.set_xlim(-1.6, 1.6); a.set_ylim(-1.3, 2.3); a.legend(loc='upper center', ncol=1, fontsize=8)
    a.set_title('Distance 1 from the centre')
    for v, c, l in [((1, 2), C0, 'a = (1, 2)'), ((4, 6), C1, 'b = (4, 6)'), ((5, 1), C2, 'c = (5, 1)')]:
        b.annotate('', v, (0, 0), arrowprops=dict(arrowstyle='-|>', color=c, lw=2)); b.text(v[0] + .15, v[1], l, color=c, fontsize=9.5)
    from matplotlib.patches import Arc
    b.add_patch(Arc((0, 0), 2.4, 2.4, theta1=np.degrees(np.arctan2(1, 5)), theta2=np.degrees(np.arctan2(2, 1)), color=MUTED))
    b.text(2.7, 1.25, 'a vs c: large angle\ncos dist 0.48', fontsize=8.5, color=MUTED)
    b.text(.2, 4.6, 'a vs b: small angle\ncos dist 0.008', fontsize=8.5, color=MUTED)
    b.set_xlim(0, 7); b.set_ylim(0, 7); b.set_aspect('equal'); b.set_title('Cosine compares directions')
    return f

@fig('m0/loss', 'Left: with two outliers, the MSE line is dragged upwards while the MAE line follows the bulk of the data. Right: how much each loss charges for a residual of a given size (Huber δ = 1).')
def _():
    r = RNG(4); x = np.linspace(0, 1, 20); y = .6 * x + .2 + r.normal(0, .04, 20); y[16] += 1.0; y[18] += .9
    A = np.c_[x, np.ones_like(x)]; mse = np.linalg.lstsq(A, y, rcond=None)[0]
    w = np.zeros(2)
    for it in range(4000): g = A.T @ np.sign(A @ w - y) / 20; w -= .05 / (1 + it / 500) * g
    f, (a, b) = axes(2)
    a.scatter(x, y, s=20, c=C0, edgecolors='white', lw=.4); a.scatter(x[[16, 18]], y[[16, 18]], s=60, facecolors='none', edgecolors=BAD, lw=1.6)
    a.plot(x, A @ mse, c=C1, label='best line for MSE'); a.plot(x, A @ w, c=C2, label='best line for MAE'); a.text(x[16] - .02, y[16] + .04, 'outliers', color=BAD, ha='right', fontsize=9)
    a.legend(loc='upper left'); a.set_xlabel('x'); a.set_ylabel('y')
    e = np.linspace(-3, 3, 300)
    b.plot(e, e ** 2, c=C1, label='squared  e²'); b.plot(e, np.abs(e), c=C2, label='absolute  |e|')
    b.plot(e, np.where(np.abs(e) <= 1, .5 * e ** 2, np.abs(e) - .5), c=C0, ls='--', label='Huber')
    b.set_ylim(0, 4.5); b.set_xlabel('residual e'); b.set_ylabel('loss'); b.legend(loc='upper center')
    return f

@fig('m0/gradient-descent', 'Gradient descent on the MSE landscape of a straight line, from the same start, with three learning rates: too small (crawls), good (reaches the bottom), too large (zig-zags across the valley).')
def _():
    r = RNG(1); x = r.uniform(-1, 1, 40); y = .8 * x + .3 + r.normal(0, .1, 40)
    L = lambda w, b: np.mean((w * x[:, None, None] + b - y[:, None, None]) ** 2, 0)
    W, B = np.meshgrid(np.linspace(-2.5, 3, 160), np.linspace(-2, 2.5, 160))
    f, ax = axes(1, 6.4, 3.4)
    ax.contour(W, B, L(W, B), levels=np.geomspace(.01, 8, 14), colors=LINE, linewidths=1)
    ax.contourf(W, B, L(W, B), levels=np.geomspace(.01, 8, 14), cmap='Blues_r', alpha=.25)
    for lr, c, lab in [(.05, C2, 'η = 0.05 (too small)'), (.4, C0, 'η = 0.4'), (.97, C1, 'η = 0.97 (too large)')]:
        w, b = -2, 2; P = [(w, b)]
        for _ in range(25):
            e = w * x + b - y; w, b = w - lr * 2 * np.mean(e * x), b - lr * 2 * np.mean(e); P.append((w, b))
        P = np.array(P); ax.plot(*P.T, '-o', c=c, ms=3, lw=1.5, label=lab)
    ax.scatter([-2], [2], c=INK, s=40, zorder=5); ax.text(-2.1, 2.15, 'start', fontsize=9)
    ax.set_xlabel('slope w'); ax.set_ylabel('intercept b'); ax.legend(loc='lower right'); ax.set_xlim(-2.5, 3); ax.set_ylim(-2, 2.5)
    return f

def poly_fit(x, y, d, lam=0):
    A = np.vander(x, d + 1); return np.linalg.solve(A.T @ A + lam * np.eye(d + 1), A.T @ y)

@fig('m0/cross-validation', 'Left: 5-fold cross-validation. Each round trains on four folds (blue) and scores the fifth (orange). Right: training error keeps falling with the polynomial degree, while the cross-validation error finds the sweet spot, close to the true test error.')
def _():
    f, (a, b) = axes(2, gridspec_kw={'width_ratios': [1, 1.2]})
    clean(a); a.set_xlim(0, 5.6); a.set_ylim(-.2, 5.4)
    for rnd in range(5):
        for k in range(5):
            a.add_patch(Rectangle((k * 1.0 + .5, 4.2 - rnd), .92, .7, fc=C1 if k == rnd else '#cfdcf5', ec='white'))
        a.text(.35, 4.55 - rnd, f'round {rnd + 1}', ha='right', va='center', fontsize=8.5, color=MUTED)
    a.text(3, -.1, 'training points split into 5 folds', ha='center', fontsize=9, color=MUTED)
    r = RNG(2); fx = lambda t: np.sin(3 * t); x = r.uniform(-1, 1, 40); y = fx(x) + r.normal(0, .25, 40)
    xt = r.uniform(-1, 1, 400); yt = fx(xt) + r.normal(0, .25, 400)
    ds = range(1, 13); tr, cv, te = [], [], []
    idx = np.arange(40) % 5
    for d in ds:
        c = poly_fit(x, y, d); tr.append(np.mean((np.polyval(c, x) - y) ** 2)); te.append(np.mean((np.polyval(c, xt) - yt) ** 2))
        cv.append(np.mean([np.mean((np.polyval(poly_fit(x[idx != k], y[idx != k], d), x[idx == k]) - y[idx == k]) ** 2) for k in range(5)]))
    b.plot(ds, tr, '-o', ms=3, c=C0, label='training'); b.plot(ds, cv, '-o', ms=3, c=C1, label='cross-validation'); b.plot(ds, te, '--', c=MUTED, label='test (peeking)')
    k = int(np.argmin(cv)); b.scatter(ds[k], cv[k], s=90, facecolors='none', edgecolors=C1, lw=2)
    b.set_yscale('log'); b.set_xlabel('polynomial degree'); b.set_ylabel('mean squared error'); b.legend()
    return f

@fig('m0/bias-variance', 'Twenty fits, each to a fresh sample from the same wave (dashed). Degree 1 is consistently wrong (bias); degree 12 is right on average but all over the place (variance). Right: the error splits into bias² + variance, and the total is lowest in between.')
def _():
    r = RNG(5); fx = lambda t: np.sin(2.5 * t); xs = np.linspace(-1, 1, 200)
    f, ax = axes(3, 9.2, 2.9)
    res = {}
    for d in range(1, 13):
        P = []
        for s in range(200):
            x = r.uniform(-1, 1, 20); y = fx(x) + r.normal(0, .3, 20); P.append(np.polyval(poly_fit(x, y, d, 1e-6), xs))
        P = np.clip(np.array(P), -4, 4); res[d] = (np.mean((P.mean(0) - fx(xs)) ** 2), np.mean(P.var(0)), P)
    for a, d, c in [(ax[0], 1, C0), (ax[1], 12, C1)]:
        for p in res[d][2][:20]: a.plot(xs, p, c=c, lw=.8, alpha=.45)
        a.plot(xs, fx(xs), '--', c=INK, lw=1.6); a.set_ylim(-2.2, 2.2); a.set_title(f'degree {d}'); a.set_xticks([]); a.set_yticks([])
    ds = list(res); b2 = [res[d][0] for d in ds]; v = [res[d][1] for d in ds]
    ax[2].plot(ds, b2, c=C0, label='bias²'); ax[2].plot(ds, v, c=C1, label='variance'); ax[2].plot(ds, np.add(b2, v), c=INK, label='total')
    ax[2].set_yscale('log'); ax[2].set_xlabel('degree'); ax[2].legend(); ax[2].set_title('error parts')
    return f

@fig('m0/metrics', 'Left: the confusion matrix for the worked example. Right: the ROC curve of a classifier; each dot is one threshold. Lowering the threshold moves you up and to the right: more true positives, more false alarms.')
def _():
    f, (a, b) = axes(2, gridspec_kw={'width_ratios': [1, 1.15]})
    clean(a); a.set_xlim(-1.2, 2.2); a.set_ylim(-.6, 2.6)
    vals = [[('TP', 8, OK), ('FN', 2, BAD)], [('FP', 7, BAD), ('TN', 83, OK)]]
    for i in range(2):
        for j in range(2):
            n, v, c = vals[i][j]
            a.add_patch(Rectangle((j, 1 - i), .96, .96, fc=c, alpha=.14 if c == OK else .12, ec=c))
            a.text(j + .48, 1.6 - i, str(v), ha='center', va='center', fontsize=17, weight='bold', color=INK); a.text(j + .48, 1.22 - i, n, ha='center', fontsize=9, color=c)
    a.text(1, 2.25, 'predicted', ha='center', color=MUTED); a.text(.48, 2.02, 'ill', ha='center', fontsize=9); a.text(1.48, 2.02, 'healthy', ha='center', fontsize=9)
    a.text(-.15, 1.5, 'ill', ha='right', va='center', fontsize=9); a.text(-.15, .5, 'healthy', ha='right', va='center', fontsize=9); a.text(-.95, 1, 'actual', rotation=90, va='center', color=MUTED)
    r = RNG(7); pos = r.normal(1.2, 1, 300); neg = r.normal(-.3, 1, 700)
    th = np.linspace(-4, 5, 300); tpr = [(pos >= t).mean() for t in th]; fpr = [(neg >= t).mean() for t in th]
    auc = -np.trapezoid(tpr, fpr)
    b.fill_between(fpr, tpr, color=ACC, alpha=.08); b.plot(fpr, tpr, c=ACC, label=f'model (AUC = {auc:.2f})'); b.plot([0, 1], [0, 1], '--', c=MUTED, lw=1, label='guessing (AUC = 0.5)')
    for t, c in [(1.5, C2), (.5, C0), (-.5, C1)]:
        b.scatter((neg >= t).mean(), (pos >= t).mean(), s=50, c=c, zorder=4); b.text((neg >= t).mean() + .03, (pos >= t).mean() - .07, f'threshold {t:g}', fontsize=8.5, color=c)
    b.set_xlabel('false-positive rate'); b.set_ylabel('true-positive rate (recall)'); b.legend(loc='lower right'); b.set_aspect('equal')
    return f

@fig('m0/feature-scaling', 'The same gradient descent, 30 steps, on the loss for two features. Left: unscaled, the bowl is a thin valley and the path zig-zags. Right: standardised, the bowl is round and the path goes straight to the bottom.')
def _():
    f, ax = axes(2)
    for a, H, lr, t in [(ax[0], np.array([[1, 0], [0, 12]]), .155, 'not scaled'), (ax[1], np.array([[1, 0], [0, 1.2]]), .7, 'standardised')]:
        W1, W2 = np.meshgrid(np.linspace(-3, 3, 200), np.linspace(-3, 3, 200))
        Z = .5 * (H[0, 0] * W1 ** 2 + H[1, 1] * W2 ** 2)
        a.contour(W1, W2, Z, levels=np.geomspace(.02, 40, 12), colors=LINE); a.contourf(W1, W2, Z, levels=np.geomspace(.02, 40, 12), cmap='Blues_r', alpha=.25)
        w = np.array([-2.6, 1.5]); P = [w.copy()]
        for _ in range(30): w = w - lr * H @ w; P.append(w.copy())
        P = np.array(P); a.plot(*P.T, '-o', ms=3, c=C1, lw=1.4); a.scatter(0, 0, marker='*', s=140, c=INK, zorder=5)
        a.set_title(t); a.set_xlabel('weight w₁'); a.set_ylabel('weight w₂'); a.set_aspect('equal')
    return f

# ---------------- Module 1 ----------------
@fig('m1/linear-regression', 'The least-squares line through noisy points. Each red segment is a residual; training makes the sum of their squares as small as possible.')
def _():
    r = RNG(8); x = r.uniform(0, 10, 18); y = 1.5 * x + 2 + r.normal(0, 2, 18)
    w, b = np.polyfit(x, y, 1)
    f, ax = axes(1, 6.2, 3.2)
    for xi, yi in zip(x, y): ax.plot([xi, xi], [yi, w * xi + b], c=BAD, lw=1.2, alpha=.8)
    ax.scatter(x, y, s=24, c=C0, edgecolors='white', zorder=3); xs = np.linspace(0, 10, 2); ax.plot(xs, w * xs + b, c=ACC)
    ax.text(.4, w * 9.5 + b + 1.5, f'ŷ = {w:.2f}x + {b:.2f}', color=ACC, fontsize=10, ha='left', transform=ax.transData)
    ax.set_xlabel('x'); ax.set_ylabel('y')
    return f

@fig('m1/polynomial-regression', 'The same 15 noisy points fitted with degree 1, 4 and 14. Degree 1 underfits, degree 4 follows the pattern, degree 14 passes through every point and swings wildly between them.')
def _():
    r = RNG(9); fx = lambda t: np.sin(3 * t); x = np.sort(r.uniform(-1, 1, 15)); y = fx(x) + r.normal(0, .2, 15); xs = np.linspace(-1, 1, 400)
    f, ax = axes(3, 9.2, 2.8, sharey=True)
    for a, d, t in zip(ax, [1, 4, 14], ['degree 1: underfit', 'degree 4: good', 'degree 14: overfit']):
        a.plot(xs, fx(xs), '--', c=MUTED, lw=1); a.plot(xs, np.polyval(np.polyfit(x, y, d), xs), c=[C0, OK, C1][[1, 4, 14].index(d)])
        a.scatter(x, y, s=20, c=INK, zorder=3); a.set_ylim(-2, 2); a.set_title(t)
    return f

def lasso_cd(A, y, alpha, it=300):
    w = np.zeros(A.shape[1]); n = len(y)
    for _ in range(it):
        for j in range(A.shape[1]):
            rj = y - A @ w + A[:, j] * w[j]; z = A[:, j] @ A[:, j] / n; rho = A[:, j] @ rj / n
            w[j] = np.sign(rho) * max(abs(rho) - alpha / 2, 0) / z
    return w

@fig('m1/ridge-lasso', 'How each weight of a degree-8 polynomial changes as the penalty α grows. Ridge (left) shrinks all weights smoothly; lasso (right) switches them off one by one, exactly to zero.')
def _():
    r = RNG(10); x = r.uniform(-1, 1, 30); y = np.sin(3 * x) + r.normal(0, .2, 30)
    A = np.vander(x, 9, increasing=True)[:, 1:]; A = (A - A.mean(0)) / A.std(0); y = y - y.mean()
    al = np.geomspace(1e-3, 3, 40)
    R = np.array([np.linalg.solve(A.T @ A / 30 + a * np.eye(8), A.T @ y / 30) for a in al]); Lw = np.array([lasso_cd(A, y, a) for a in al])
    f, ax = axes(2, sharey=True)
    cols = plt.get_cmap('viridis')(np.linspace(0, .9, 8))
    for j in range(8): ax[0].plot(al, R[:, j], c=cols[j], lw=1.5); ax[1].plot(al, Lw[:, j], c=cols[j], lw=1.5)
    for a, t in zip(ax, ['Ridge (L2)', 'Lasso (L1)']): a.set_xscale('log'); a.set_xlabel('penalty α'); a.set_title(t); a.axhline(0, c=MUTED, lw=.8)
    ax[0].set_ylabel('weight value'); ax[0].set_ylim(-2.5, 2.5)
    return f

@fig('m1/logistic-regression', 'Left: the sigmoid turns any score z into a probability; the boundary is where z = 0 and p = 0.5. Right: the probability map of a trained model on two classes, with the p = 0.5 boundary.')
def _():
    f, (a, b) = axes(2)
    z = np.linspace(-7, 7, 300); a.plot(z, 1 / (1 + np.exp(-z)), c=ACC); a.axhline(.5, c=MUTED, ls='--', lw=1); a.axvline(0, c=MUTED, ls='--', lw=1)
    a.scatter([.5], [1 / (1 + np.exp(-.5))], c=C1, zorder=4); a.text(.8, .56, 'z = 0.5 → p = 0.62', color=C1, fontsize=9)
    a.set_xlabel('score z = w·x + b'); a.set_ylabel('p = σ(z)')
    X, y = blobs(60, [(-1, -.6), (1, .8)], .75, 11); Xb = np.c_[X, np.ones(len(X))]; w = np.zeros(3)
    for _ in range(3000): p = 1 / (1 + np.exp(-Xb @ w)); w -= .1 * Xb.T @ (p - y) / len(y)
    gx, gy = np.meshgrid(np.linspace(-3.5, 3.5, 200), np.linspace(-3, 3.5, 200)); P = 1 / (1 + np.exp(-(w[0] * gx + w[1] * gy + w[2])))
    cs = b.contourf(gx, gy, P, levels=np.linspace(0, 1, 11), cmap='RdBu_r', alpha=.35); b.contour(gx, gy, P, levels=[.5], colors=INK, linewidths=1.6)
    b.scatter(*X[y == 0].T, s=14, c=ACC, edgecolors='white', lw=.4); b.scatter(*X[y == 1].T, s=14, c=BAD, edgecolors='white', lw=.4)
    plt.colorbar(cs, ax=b, label='P(red class)', ticks=[0, .5, 1]); b.set_xticks([]); b.set_yticks([])
    return f

def knn_pred(Xtr, ytr, k):
    def p(Q):
        d = ((Q[:, None, :] - Xtr[None]) ** 2).sum(-1); nn = np.argsort(d, 1)[:, :k]
        return np.array([np.bincount(ytr[r], minlength=2).argmax() for r in nn])
    return p

@fig('m1/knn', 'k-nearest neighbours on two moons. With k = 1 every training point carves out its own island (overfitting); with k = 15 the boundary is smooth; with k = 101 it is too smooth to follow the moons.')
def _():
    X, y = moons(60, .28, 12); f, ax = axes(3, 9.2, 2.8)
    for a, k in zip(ax, [1, 15, 101]): regions(a, knn_pred(X, y, k), X, y, res=120); a.set_title(f'k = {k}'); a.set_xticks([]); a.set_yticks([])
    return f

@fig('m1/naive-bayes', "Naive Bayes in one dimension. Each class gets a bell curve scaled by its prior (left). Bayes' rule turns them into the probability of each class at every x (right); the boundary moves towards the rarer class.")
def _():
    from math import pi
    g = lambda x, m, s: np.exp(-(x - m) ** 2 / (2 * s * s)) / np.sqrt(2 * pi * s * s)
    x = np.linspace(-4, 6, 400); pa, pb = .75, .25; la, lb = pa * g(x, 0, 1), pb * g(x, 2.5, 1.2)
    f, (a, b) = axes(2)
    a.fill_between(x, la, color=C0, alpha=.2); a.plot(x, la, c=C0, label='P(A)·P(x|A),  prior 0.75'); a.fill_between(x, lb, color=C1, alpha=.2); a.plot(x, lb, c=C1, label='P(B)·P(x|B),  prior 0.25')
    a.legend(loc='upper right', fontsize=8); a.set_xlabel('feature x'); a.set_ylim(0, .42)
    pb_x = lb / (la + lb); b.plot(x, 1 - pb_x, c=C0, label='P(A | x)'); b.plot(x, pb_x, c=C1, label='P(B | x)')
    xb = x[np.argmin(np.abs(pb_x - .5))]; b.axvline(xb, c=INK, ls='--', lw=1); b.text(xb + .2, .35, f'boundary x = {xb:.2f}\n(midpoint would be 1.25)', fontsize=8.5)
    b.legend(loc='center left'); b.set_xlabel('feature x')
    return f

def tree_fit(X, y, depth, minleaf=1):
    def gini(v): p = np.bincount(v, minlength=2) / len(v); return 1 - (p ** 2).sum()
    def grow(idx, d):
        v = y[idx]; maj = np.bincount(v, minlength=2).argmax()
        if d == 0 or gini(v) == 0 or len(idx) < 2 * minleaf: return ('leaf', maj)
        best = None
        for j in range(2):
            xs = np.unique(X[idx, j])
            for t in (xs[:-1] + xs[1:]) / 2:
                L, R = idx[X[idx, j] <= t], idx[X[idx, j] > t]
                if len(L) < minleaf or len(R) < minleaf: continue
                s = (len(L) * gini(y[L]) + len(R) * gini(y[R])) / len(idx)
                if best is None or s < best[0]: best = (s, j, t, L, R)
        if best is None: return ('leaf', maj)
        return ('node', best[1], best[2], grow(best[3], d - 1), grow(best[4], d - 1))
    return grow(np.arange(len(y)), depth)

def tree_pred(T, Q):
    def one(q, t):
        while t[0] == 'node': t = t[3] if q[t[1]] <= t[2] else t[4]
        return t[1]
    return np.array([one(q, T) for q in Q])

def tree_lines(ax, T, lo, hi):
    if T[0] == 'leaf': return
    _, j, t, L, R = T
    if j == 0: ax.plot([t, t], [lo[1], hi[1]], c=INK, lw=1.2); tree_lines(ax, L, lo, (t, hi[1])); tree_lines(ax, R, (t, lo[1]), hi)
    else: ax.plot([lo[0], hi[0]], [t, t], c=INK, lw=1.2); tree_lines(ax, L, lo, (hi[0], t)); tree_lines(ax, R, (lo[0], t), hi)

@fig('m1/decision-tree', 'A decision tree cuts the plane with straight, axis-aligned lines. Depth 1 is one cut (a stump); depth 3 already follows the classes; depth 8 also carves out boxes around single noisy points.')
def _():
    X, y = ring(70, 13); X += RNG(1).normal(0, .12, X.shape); f, ax = axes(3, 9.2, 2.8)
    lo, hi = X.min(0) - .2, X.max(0) + .2
    for a, d in zip(ax, [1, 3, 8]):
        T = tree_fit(X, y, d); regions(a, lambda Q: tree_pred(T, Q), X, y, lim=(lo, hi), res=110); tree_lines(a, T, lo, hi)
        a.set_title(f'max depth {d}'); a.set_xticks([]); a.set_yticks([])
    return f

@fig('m1/random-forest', 'Why many voters beat one: if each tree is right 60%, 70% or 80% of the time and trees err independently, the majority vote becomes almost always right as trees are added. Correlated trees gain less, which is why forests inject randomness.')
def _():
    from math import comb
    f, ax = axes(1, 6.4, 3.1)
    T = np.arange(1, 102, 2)
    for p, c in [(.6, C2), (.7, C0), (.8, C1)]:
        acc = [sum(comb(t, k) * p ** k * (1 - p) ** (t - k) for k in range(t // 2 + 1, t + 1)) for t in T]
        ax.plot(T, acc, c=c, label=f'each tree right {int(p * 100)}%')
    ax.axhline(1, c=MUTED, lw=.8); ax.set_xlabel('number of independent trees voting'); ax.set_ylabel('P(majority vote is right)'); ax.legend(loc='lower right'); ax.set_ylim(.55, 1.01)
    return f

@fig('m1/boosting', 'AdaBoost with decision stumps on a circular class. After 1 round there is one straight cut; after 10 the cuts start to enclose the class; after 100 the weighted vote of many simple cuts draws a curved shape.')
def _():
    X, y = ring(80, 14); X += RNG(2).normal(0, .1, X.shape); ys = 2 * y - 1; n = len(y)
    cand = [(j, t) for j in range(2) for t in np.linspace(-1.2, 1.2, 49)]
    w = np.ones(n) / n; H = []
    for _ in range(100):
        best = None
        for j, t in cand:
            for s in (1, -1):
                h = s * np.where(X[:, j] > t, 1, -1); e = w[h != ys].sum()
                if best is None or e < best[0]: best = (e, j, t, s, h)
        e, j, t, s, h = best; e = max(e, 1e-9); a = .5 * np.log((1 - e) / e); w = w * np.exp(-a * ys * h); w /= w.sum(); H.append((a, j, t, s))
    def pred(Q, m): return (sum(a * s * np.where(Q[:, j] > t, 1, -1) for a, j, t, s in H[:m]) > 0).astype(int)
    f, ax = axes(3, 9.2, 2.8)
    for a, m in zip(ax, [1, 10, 100]): regions(a, lambda Q: pred(Q, m), X, y, res=120); a.set_title(f'{m} round{"s" if m > 1 else ""}'); a.set_xticks([]); a.set_yticks([])
    return f

@fig('m1/linear-svm', 'The SVM street. The solid line is the boundary w·x + b = 0; the dashed lines are the street edges w·x + b = ±1, a width 2/‖w‖ apart. Only the ringed points, the support vectors, touch the street and decide where it goes.')
def _():
    X, y = blobs(25, [(-1.6, -1.2), (1.4, 1.3)], .55, 15); ys = 2 * y - 1
    w, b = np.zeros(2), 0.
    for ep in range(1, 3000):
        lr = 1 / (.01 * ep + 50); m = ys * (X @ w + b) < 1
        w -= lr * (.01 * w - (ys[m, None] * X[m]).sum(0) / len(y) * 10); b += lr * ys[m].sum() / len(y) * 10
    f, ax = axes(1, 6, 3.4)
    gx = np.linspace(-3.5, 3.5, 2)
    for off, ls in [(0, '-'), (1, '--'), (-1, '--')]: ax.plot(gx, (off - b - w[0] * gx) / w[1], ls, c=INK, lw=1.6 if off == 0 else 1.1)
    ax.fill_between(gx, (1 - b - w[0] * gx) / w[1], (-1 - b - w[0] * gx) / w[1], color=ACC, alpha=.08)
    ax.scatter(*X[y == 0].T, c=C0, s=20, edgecolors='white'); ax.scatter(*X[y == 1].T, c=C1, s=20, edgecolors='white')
    sv = np.abs(ys * (X @ w + b)) <= 1.05; ax.scatter(*X[sv].T, s=110, facecolors='none', edgecolors=INK, lw=1.4)
    ax.set_xlim(-3.5, 3.5); ax.set_ylim(-3.2, 3.2); ax.set_aspect('equal'); ax.text(.2, -2.9, f'width = 2/‖w‖ = {2 / np.linalg.norm(w):.2f}', fontsize=9.5)
    return f

@fig('m1/kernel-svm', 'The kernel idea in one dimension. Left: blue points sit between orange ones, so no single cut separates them. Right: add the feature x², and a straight line now separates the classes. Kernels do this without building the new features.')
def _():
    r = RNG(16); xa = r.uniform(-1, 1, 14); xb = np.r_[r.uniform(-2.4, -1.4, 7), r.uniform(1.4, 2.4, 7)]
    f, (a, b) = axes(2, gridspec_kw={'width_ratios': [1, 1]})
    a.scatter(xa, np.zeros_like(xa), c=C0, s=30, zorder=3); a.scatter(xb, np.zeros_like(xb), c=C1, s=30, zorder=3); a.axhline(0, c=LINE)
    a.set_yticks([]); a.set_xlabel('x'); a.set_ylim(-1, 1); a.set_title('one feature: no cut works')
    b.scatter(xa, xa ** 2, c=C0, s=30, zorder=3); b.scatter(xb, xb ** 2, c=C1, s=30, zorder=3); b.axhline(1.6, c=INK, lw=1.6)
    xs = np.linspace(-2.5, 2.5, 100); b.plot(xs, xs ** 2, c=LINE, lw=1); b.set_xlabel('x'); b.set_ylabel('x²'); b.set_title('add x²: a line separates them')
    return f

# ---------------- Module 2 ----------------
def kmeans_steps(X, C, n):
    out = [C.copy()]
    for _ in range(n):
        lab = ((X[:, None] - C[None]) ** 2).sum(-1).argmin(1); C = np.array([X[lab == k].mean(0) for k in range(len(C))]); out.append(C.copy())
    return out, lab

@fig('m2/k-means', 'k-means with k = 3 from poor starting centres. Each round assigns points to the nearest centre (colours) and moves each centre (×) to the mean of its points; the trails show where the centres came from.')
def _():
    X, _ = blobs(50, [(0, 0), (3, .5), (1.5, 2.8)], .55, 17); C0_ = np.array([[0, 2.5], [.4, 2.8], [.2, 2.2]])
    f, ax = axes(3, 9.2, 2.9)
    for a, n in zip(ax, [1, 2, 6]):
        hist, lab = kmeans_steps(X, C0_.copy(), n)
        for k in range(3): a.scatter(*X[lab == k].T, s=12, c=PAL[k], alpha=.8)
        H = np.array(hist)
        for k in range(3): a.plot(H[:, k, 0], H[:, k, 1], '-', c=INK, lw=1, alpha=.6); a.scatter(*H[-1, k], marker='X', s=110, c=PAL[k], edgecolors=INK, zorder=5)
        a.set_title(f'after {n} round{"s" if n > 1 else ""}'); a.set_xticks([]); a.set_yticks([])
    return f

@fig('m2/hierarchical', 'The dendrogram for the worked example (points 0, 1, 5, 6, 20, single linkage). Each join is drawn at the distance where the merge happened. The tallest gap (between 4 and 14) suggests cutting into two clusters.')
def _():
    f, ax = axes(1, 6.2, 3.2)
    xs = {0: 0, 1: 1, 5: 2, 6: 3, 20: 4}
    def U(x1, x2, h1, h2, h, c=ACC): ax.plot([x1, x1, x2, x2], [h1, h, h, h2], c=c, lw=1.8)
    U(0, 1, 0, 0, 1); U(2, 3, 0, 0, 1); U(.5, 2.5, 1, 1, 4); U(1.5, 4, 4, 0, 14, C1)
    ax.set_xticks(range(5)); ax.set_xticklabels(['0', '1', '5', '6', '20']); ax.set_xlabel('point'); ax.set_ylabel('merge distance')
    ax.axhline(9, c=BAD, ls='--', lw=1.2); ax.text(2.4, 9.4, 'cut here → 2 clusters', color=BAD, ha='center', fontsize=9)
    ax.annotate('', (3.6, 4), (3.6, 14), arrowprops=dict(arrowstyle='<->', color=MUTED)); ax.text(3.55, 6.2, 'big gap', ha='right', color=MUTED, fontsize=8.5)
    ax.set_ylim(0, 15.5); ax.grid(axis='x')
    return f

@fig('m2/dbscan', 'DBSCAN on two moons with a few stray points. Large dots are core points (at least minPts neighbours within ε, circle shown for one), small dots are border points, crosses are noise. The curved clusters come out right without choosing k.')
def _():
    X, _ = moons(80, .07, 18); X = np.vstack([X, RNG(3).uniform([-1.3, -.9], [2.3, 1.4], (12, 2))])
    eps, mp = .22, 5; D = np.sqrt(((X[:, None] - X[None]) ** 2).sum(-1)); nb = D <= eps; core = nb.sum(1) >= mp
    lab = -np.ones(len(X), int); c = 0
    for i in range(len(X)):
        if core[i] and lab[i] < 0:
            st = [i]; lab[i] = c
            while st:
                p = st.pop()
                for q in np.where(nb[p])[0]:
                    if lab[q] < 0:
                        lab[q] = c
                        if core[q]: st.append(q)
            c += 1
    f, ax = axes(1, 6.4, 3.3)
    for k in range(c):
        m = lab == k; ax.scatter(*X[m & core].T, s=26, c=PAL[k % 4]); ax.scatter(*X[m & ~core].T, s=10, c=PAL[k % 4], alpha=.7)
    ax.scatter(*X[lab < 0].T, marker='x', s=30, c=INK, label='noise')
    i0 = np.where(core)[0][5]; ax.add_patch(Circle(X[i0], eps, fc='none', ec=INK, ls='--')); ax.text(X[i0, 0] + .25, X[i0, 1] + .1, 'ε', fontsize=12)
    ax.set_aspect('equal'); ax.set_xticks([]); ax.set_yticks([]); ax.legend(loc='lower left')
    return f

@fig('m2/gmm', 'A Gaussian mixture fitted with EM to stretched, tilted clusters. Each ellipse is one component (1 and 2 standard deviations). Points are coloured by their membership; faded points sit between clouds and belong partly to both.')
def _():
    r = RNG(19); A = r.multivariate_normal([0, 0], [[2, 1.5], [1.5, 1.5]], 120); B = r.multivariate_normal([3.5, -.5], [[.4, -.3], [-.3, .8]], 90)
    X = np.vstack([A, B]); k = 2; mu = X[[0, 150]].copy(); S = np.array([np.eye(2)] * 2); pi = np.ones(2) / 2
    def N(X, m, C): d = X - m; return np.exp(-.5 * np.einsum('ij,jk,ik->i', d, np.linalg.inv(C), d)) / (2 * np.pi * np.sqrt(np.linalg.det(C)))
    for _ in range(60):
        R = np.c_[[pi[j] * N(X, mu[j], S[j]) for j in range(k)]].T; R /= R.sum(1, keepdims=True); Nk = R.sum(0)
        pi = Nk / len(X); mu = (R.T @ X) / Nk[:, None]; S = np.array([((R[:, j, None] * (X - mu[j])).T @ (X - mu[j])) / Nk[j] + 1e-6 * np.eye(2) for j in range(k)])
    f, ax = axes(1, 6.4, 3.3)
    from matplotlib.colors import to_rgb
    c0, c1 = np.array(to_rgb(C0)), np.array(to_rgb(C1)); cols = R[:, :1] * c0 + R[:, 1:] * c1
    ax.scatter(*X.T, s=14, c=cols, alpha=.85)
    for j, c in zip(range(k), [C0, C1]): ellipse(ax, mu[j], S[j], c); ax.scatter(*mu[j], marker='+', s=120, c=INK)
    ax.set_aspect('equal'); ax.set_xticks([]); ax.set_yticks([])
    return f

@fig('m2/pca', 'PCA on a tilted cloud. The arrows are the principal components, scaled by their spread. Right: keeping only PC1 projects every point onto that line; the short segments are the information that is thrown away.')
def _():
    r = RNG(20); X = r.multivariate_normal([0, 0], [[2, 1.2], [1.2, 1.2]], 80); X -= X.mean(0)
    vals, vecs = np.linalg.eigh(np.cov(X.T)); o = vals.argsort()[::-1]; vals, vecs = vals[o], vecs[:, o]; vecs = vecs * np.sign(vecs[0] + 1e-9)
    f, (a, b) = axes(2)
    a.scatter(*X.T, s=12, c=C0, alpha=.8)
    for k, c in zip(range(2), [C1, C2]): v = vecs[:, k] * 2 * np.sqrt(vals[k]); a.annotate('', v, (0, 0), arrowprops=dict(arrowstyle='-|>', color=c, lw=2.4)); a.text(*(v * 1.12), f'PC{k + 1}  ({vals[k] / vals.sum():.0%})', color=c, fontsize=9.5, ha='center')
    a.set_aspect('equal'); a.set_title('principal directions')
    P = (X @ vecs[:, :1]) @ vecs[:, :1].T
    for p, q in zip(X, P): b.plot([p[0], q[0]], [p[1], q[1]], c=BAD, lw=.8, alpha=.7)
    b.scatter(*X.T, s=10, c=C0, alpha=.5); b.scatter(*P.T, s=12, c=C1); b.set_aspect('equal'); b.set_title('keep 1 component')
    for z in (a, b): z.set_xlim(-4, 4); z.set_ylim(-3, 3)
    return f

@fig('m2/tsne', 'The two similarity curves of t-SNE. In the original space neighbours are scored with a Gaussian (falls fast); on the 2-D map with a heavy-tailed Student t (falls slowly). Matching them forces dissimilar points far apart on the map, which opens gaps between clusters.')
def _():
    d = np.linspace(0, 6, 300); f, ax = axes(1, 6.4, 3.1)
    ax.plot(d, np.exp(-d ** 2 / 2), c=C0, label='Gaussian  exp(−d²/2)  (original space)'); ax.plot(d, 1 / (1 + d ** 2), c=C1, label='Student t  1/(1+d²)  (map)')
    ax.axhline(.1, c=MUTED, ls=':', lw=1); ax.annotate('', (3, .1), (2.15, .1), arrowprops=dict(arrowstyle='-|>', color=INK)); ax.text(2.2, .14, 'same similarity, much farther on the map', fontsize=8.5)
    ax.set_xlabel('distance d'); ax.set_ylabel('similarity'); ax.legend()
    return f

@fig('m2/isolation-forest', 'Random cuts until a point stands alone (shaded box). The outlier (left) is isolated after very few cuts; a point inside the cluster (right) needs many more. Short paths mean strange.')
def _():
    X, _ = blobs(60, [(0, 0)], .5, 21); out = np.array([2.2, 1.8]); X = np.vstack([X, out])
    f, ax = axes(2, sharey=True)
    def isolate(a, target, seed):
        r = RNG(seed); idx = np.arange(len(X)); lo, hi = X.min(0) - .2, X.max(0) + .2; n = 0
        while len(idx) > 1 and n < 40:
            j = r.integers(2); t = r.uniform(X[idx, j].min(), X[idx, j].max())
            if j == 0: a.plot([t, t], [lo[1], hi[1]], c=C1, lw=1, alpha=.8)
            else: a.plot([lo[0], hi[0]], [t, t], c=C1, lw=1, alpha=.8)
            side = X[idx, j] <= t; idx = idx[side] if target[j] <= t else idx[~side]
            if target[j] <= t: hi = hi.copy(); hi[j] = t
            else: lo = lo.copy(); lo[j] = t
            n += 1
        a.add_patch(Rectangle(lo, *(hi - lo), fc=C1, alpha=.15)); return n
    for a, tgt, s, t in [(ax[0], out, 4, 'outlier'), (ax[1], X[3], 8, 'ordinary point')]:
        a.scatter(*X.T, s=12, c=C0); n = isolate(a, tgt, s); a.scatter(*tgt, s=90, facecolors='none', edgecolors=INK, lw=1.6)
        a.set_title(f'{t}: isolated after {n} cuts'); a.set_xlim(-1.8, 2.8); a.set_ylim(-1.8, 2.4); a.set_xticks([]); a.set_yticks([])
    return f

@fig('m2/apriori', 'The Apriori search lattice for four items. With minimum support 30%, {jam} is rare, so every set containing jam is skipped (grey) without counting it. Numbers are supports.')
def _():
    from itertools import combinations
    items = ['bread', 'milk', 'butter', 'jam']
    sup = {('bread',): .5, ('milk',): .7, ('butter',): .4, ('jam',): .15, ('bread', 'milk'): .38, ('bread', 'butter'): .32, ('milk', 'butter'): .26,
           ('bread', 'milk', 'butter'): .2}
    f, ax = axes(1, 8.6, 3.4); clean(ax); ax.set_xlim(-.2, 12.2); ax.set_ylim(-.6, 3.7)
    pos = {}
    for lvl in range(1, 4):
        S = list(combinations(items, lvl)); w = 12 / len(S)
        for i, s in enumerate(S): pos[s] = (w * (i + .5), 3 - lvl)
    for s, (x, y) in pos.items():
        for t in pos:
            if len(t) == len(s) - 1 and set(t) <= set(s): ax.plot([x, pos[t][0]], [y + .25, pos[t][1] - .25], c=LINE, lw=1, zorder=0)
    for s, (x, y) in pos.items():
        pruned = 'jam' in s and len(s) > 1; v = sup.get(s); freq = v is not None and v >= .3
        fc = '#eef0f3' if pruned else ('#e3f3ea' if freq else '#fde8e8'); ec = LINE if pruned else (OK if freq else BAD)
        lab = '+'.join(t[:3] for t in s) if len(s) > 1 else s[0]
        box(ax, x - .62, y - .25, 1.24, .5, f'{lab}\n{"skipped" if pruned else f"{v:.0%}"}', fc=fc, ec=ec, fs=7.5, tc=MUTED if pruned else INK)
    ax.text(0, 3.4, 'green = frequent (≥ 30%)    red = counted but rare    grey = never counted', fontsize=9, color=MUTED)
    return f
