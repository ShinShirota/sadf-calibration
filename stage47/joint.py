"""SADF_stage47: joint estimate of the bias structure shared over days for the application (Section 5.2).
fit_joint(ds, th0): ds = list of realfit.Data (one per day, K products or K sources + stations), th0 = T x npar starting values.
Minimises sum_t nll_t(alpha_t, r_X,t, phi) - (eta - 1) log det R(phi), eta = 2, over phi and all (alpha_t, r_X,t); analytic gradient; L-BFGS-B with the bounds of realfit.
fit_scaled: the same with B_t = c_t B, one scale of the bias covariance per day (prior log c_t ~ N(0, 1), which also fixes the scale of B).
Days with the same observation geometry share the matrices of the bias part."""
import numpy as np, scipy.linalg as sl
from scipy.optimize import minimize
S3 = np.sqrt(3.)
def groups(ds):
    G = {}
    for t, d in enumerate(ds): G.setdefault((d.n, d.src.tobytes(), d.lat_pts.tobytes(), d.elev.tobytes()), []).append(t)
    out = []
    for key, ts in G.items():
        d = ds[ts[0]]; q = np.array([len(o['pts']) for o in d.obs]); st = np.r_[0, np.cumsum(q)[:-1]]; w = np.outer(q, q).astype(float); out.append(dict(ts=ts, d=d, st=st, w=w, pt=(q == 1).all(), D=S3 * d.D, same=d.src[:, None] == d.src[None, :]))
    return out
def agg(g, K): return np.add.reduceat(np.add.reduceat(K, g['st'], 0), g['st'], 1) / g['w']
def kern(g, r):
    z = g['D'] / r; e = np.exp(-z); return agg(g, (1 + z) * e), agg(g, z * z * e)
def value_grad(rf, ds, GR, x, T, K, eta):
    a, rX, sh = np.exp(x[:T]), np.exp(x[T:2 * T]), x[2 * T:]; th = np.r_[0., 0., sh]; tau = np.exp(sh[1:2 + K]); L = rf.unpackB(th, K, False); B = np.zeros((K + 1, K + 1)); B[:K, :K] = L @ L.T; LI = rf.Lidx(K, False)
    v = 0.; ga, gx, gs = np.zeros(T), np.zeros(T), np.zeros(len(sh))
    for g in GR:
        d = g['d']; s = d.src; Kb, dKb = kern(g, np.exp(sh[0])); W = B[s][:, s]; Vb = W * Kb + d.M; Vb[np.arange(d.n), np.arange(d.n)] += tau[s] ** 2; SW = np.zeros((d.n, d.n))
        for t in g['ts']:
            K0, K1 = kern(g, rX[t]); V = a[t] * K0 + Vb; c, info = sl.lapack.dpotrf(V, lower=1)
            if info: return 1e12, np.zeros(len(x))
            ld = np.log(np.diag(c)).sum(); Vi, _ = sl.lapack.dpotri(c, lower=1); Vi = np.tril(Vi) + np.tril(Vi, -1).T; al = Vi @ ds[t].y; w = Vi - np.outer(al, al)
            v += .5 * (ds[t].y @ al) + ld; ga[t] = .5 * a[t] * np.vdot(w, K0); gx[t] = .5 * a[t] * np.vdot(w, K1); SW += w
        gs[0] += .5 * np.vdot(SW, W * dKb); dg = np.diag(SW)
        for k in range(K + 1): gs[1 + k] += tau[k] ** 2 * dg[s == k].sum()
        H = SW * Kb; Bk = np.array([[H[np.ix_(s == i, s == j)].sum() for j in range(K)] for i in range(K)])                 # derivative with respect to B
        for p, (i, j) in enumerate(LI): dL = np.zeros((K, K)); dL[i, j] = L[i, j] if i == j else 1.; gs[2 + K + p] += .5 * np.vdot(Bk, dL @ L.T + L @ dL.T)
    if eta != 1.0:                                                                                                          # LKJ penalty
        v += rf.pen(th, K, False, eta); Bd = (L ** 2).sum(1)
        for p, (i, j) in enumerate(LI): gs[2 + K + p] += -(eta - 1) * ((2 - 2 * L[i, i] ** 2 / Bd[i]) if i == j else (-2 * L[i, j] / Bd[i]))
    return v, np.r_[ga, gx, gs]
def fit_joint(rf, ds, th0, eta=2.0, maxfun=1500, check=False):
    T, K = len(ds), ds[0].K; th0 = np.asarray(th0); GR = groups(ds); x0 = np.r_[th0[:, 0], th0[:, 1], th0[0, 2:]]; b = rf.bounds(ds[0], False); f = lambda x: value_grad(rf, ds, GR, x, T, K, eta); f0, g0 = f(x0)
    if check:
        V, dV = rf.cov(ds[0], th0[0], False, True); e = np.random.default_rng(0).standard_normal(len(x0)); print('groups', len(GR), 'gradient', (f(x0 + 1e-5 * e)[0] - f(x0 - 1e-5 * e)[0]) / 2e-5, g0 @ e)
        ref = rf.pen(th0[0], K, False, eta) + sum(.5 * d.y @ np.linalg.solve(rf.cov(d, t, False), d.y) + np.log(np.diag(np.linalg.cholesky(rf.cov(d, t, False)))).sum() for d, t in zip(ds, th0)); print('objective', f0, 'reference', ref)
    sc = np.r_[np.ones(2 * T), np.full(len(x0) - 2 * T, 1 / np.sqrt(T))]                                                    # the shared parameters collect information from T days
    def fs(y): v, g = f(y * sc); return v, g * sc
    bd = [b[0]] * T + [b[1]] * T + b[2:]; o = minimize(fs, x0 / sc, jac=True, method='L-BFGS-B', bounds=[(lo / c, hi / c) for (lo, hi), c in zip(bd, sc)], options={'maxfun': maxfun, 'maxiter': maxfun, 'maxcor': 40, 'ftol': 1e-9}); o.x = np.clip(o.x * sc, [q[0] for q in bd], [q[1] for q in bd])
    TH = np.c_[o.x[:T], o.x[T:2 * T], np.tile(o.x[2 * T:], (T, 1))]; return TH, dict(f0=float(f0), f=float(o.fun), nfev=int(o.nfev), success=bool(o.success), msg=str(o.message))

def value_grad_sc(rf, ds, GR, x, T, K, eta, sd):
    a, rX, lc, sh = np.exp(x[:T]), np.exp(x[T:2 * T]), x[2 * T:3 * T], x[3 * T:]; c_ = np.exp(lc); th = np.r_[0., 0., sh]; tau = np.exp(sh[1:2 + K]); L = rf.unpackB(th, K, False); B = np.zeros((K + 1, K + 1)); B[:K, :K] = L @ L.T; LI = rf.Lidx(K, False)
    v = .5 * (lc ** 2).sum() / sd ** 2; ga, gx, gc, gs = np.zeros(T), np.zeros(T), lc / sd ** 2, np.zeros(len(sh))
    for g in GR:
        d = g['d']; s = d.src; Kb, dKb = kern(g, np.exp(sh[0])); W = B[s][:, s]; WK = W * Kb; V0 = d.M.copy(); V0[np.arange(d.n), np.arange(d.n)] += tau[s] ** 2; SW = np.zeros((d.n, d.n)); dg = np.zeros(d.n)
        for t in g['ts']:
            K0, K1 = kern(g, rX[t]); V = a[t] * K0 + c_[t] * WK + V0; c, info = sl.lapack.dpotrf(V, lower=1)
            if info: return 1e12, np.zeros(len(x))
            ld = np.log(np.diag(c)).sum(); Vi, _ = sl.lapack.dpotri(c, lower=1); Vi = np.tril(Vi) + np.tril(Vi, -1).T; al = Vi @ ds[t].y; w = Vi - np.outer(al, al)
            v += .5 * (ds[t].y @ al) + ld; ga[t] = .5 * a[t] * np.vdot(w, K0); gx[t] = .5 * a[t] * np.vdot(w, K1); gc[t] += .5 * c_[t] * np.vdot(w, WK); SW += c_[t] * w; dg += np.diag(w)
        gs[0] += .5 * np.vdot(SW, W * dKb)
        for k in range(K + 1): gs[1 + k] += tau[k] ** 2 * dg[s == k].sum()
        H = SW * Kb; Bk = np.array([[H[np.ix_(s == i, s == j)].sum() for j in range(K)] for i in range(K)])
        for p, (i, j) in enumerate(LI): dL = np.zeros((K, K)); dL[i, j] = L[i, j] if i == j else 1.; gs[2 + K + p] += .5 * np.vdot(Bk, dL @ L.T + L @ dL.T)
    v += rf.pen(th, K, False, eta); Bd = (L ** 2).sum(1)
    for p, (i, j) in enumerate(LI): gs[2 + K + p] += -(eta - 1) * ((2 - 2 * L[i, i] ** 2 / Bd[i]) if i == j else (-2 * L[i, j] / Bd[i]))
    return v, np.r_[ga, gx, gc, gs]
def fit_scaled(rf, ds, th0, eta=2.0, sd=1.0, maxfun=2000, check=False):
    T, K = len(ds), ds[0].K; th0 = np.asarray(th0); GR = groups(ds); x0 = np.r_[th0[:, 0], th0[:, 1], np.zeros(T), th0[0, 2:]]; b = rf.bounds(ds[0], False); f = lambda x: value_grad_sc(rf, ds, GR, x, T, K, eta, sd); f0, g0 = f(x0)
    if check: e = np.random.default_rng(0).standard_normal(len(x0)); print('gradient', (f(x0 + 1e-5 * e)[0] - f(x0 - 1e-5 * e)[0]) / 2e-5, g0 @ e)
    sc = np.r_[np.ones(3 * T), np.full(len(x0) - 3 * T, 1 / np.sqrt(T))]; bd = [b[0]] * T + [b[1]] * T + [(-6., 6.)] * T + b[2:]
    def fs(y): v, g = f(y * sc); return v, g * sc
    o = minimize(fs, x0 / sc, jac=True, method='L-BFGS-B', bounds=[(lo / c, hi / c) for (lo, hi), c in zip(bd, sc)], options={'maxfun': maxfun, 'maxiter': maxfun, 'maxcor': 40, 'ftol': 1e-9}); x = np.clip(o.x * sc, [q[0] for q in bd], [q[1] for q in bd])
    sh = x[3 * T:]; TH = []
    for t in range(T):                                                                                                     # the scale enters the Cholesky factor of the day
        st = sh.copy(); h = .5 * x[2 * T + t]
        for p, (i, j) in enumerate(rf.Lidx(K, False)): st[2 + K + p] = st[2 + K + p] + h if i == j else st[2 + K + p] * np.exp(h)
        TH.append(np.r_[x[t], x[T + t], st])
    return np.array(TH), dict(f0=float(f0), f=float(o.fun), nfev=int(o.nfev), success=bool(o.success), msg=str(o.message), logc=x[2 * T:3 * T].tolist(), shared=sh.tolist())
def fit_common(rf, ds, th0, eta=1.0, sd=1.0, maxfun=3000):
    """as fit_scaled with one range for the latent field of every day and for the biases (common kernel); eta = 1: no penalty on R"""
    T, K = len(ds), ds[0].K; th0 = np.asarray(th0); GR = groups(ds); b = rf.bounds(ds[0], False); ns = len(th0[0]) - 2
    def full(z): return np.r_[z[:T], np.full(T, z[2 * T]), z[T:2 * T], z[2 * T:]]
    def f(z): v, g = value_grad_sc(rf, ds, GR, full(z), T, K, eta, sd); gs = g[3 * T:].copy(); gs[0] += g[T:2 * T].sum(); return v, np.r_[g[:T], g[2 * T:3 * T], gs]
    z0 = np.r_[th0[:, 0], np.zeros(T), th0[0, 2:]]; sc = np.r_[np.ones(2 * T), np.full(ns, 1 / np.sqrt(T))]; bd = [b[0]] * T + [(-6., 6.)] * T + b[2:]
    def fs(y): v, g = f(y * sc); return v, g * sc
    o = minimize(fs, z0 / sc, jac=True, method='L-BFGS-B', bounds=[(lo / c, hi / c) for (lo, hi), c in zip(bd, sc)], options={'maxfun': maxfun, 'maxiter': maxfun, 'maxcor': 40, 'ftol': 1e-10}); z = o.x * sc
    return dict(la=z[:T].tolist(), lc=z[T:2 * T].tolist(), sh=z[2 * T:].tolist(), f=float(o.fun), nfev=int(o.nfev), success=bool(o.success), msg=str(o.message))
