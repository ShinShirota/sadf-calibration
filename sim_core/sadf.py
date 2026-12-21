"""Common parts for the simulations. Estimation model with independent biases (optionally a bias term shared by all sources), with calibration data.
Two point sources (100 points each), one areal source (50 cells, each a 3x3 set of points), m calibration points."""
import numpy as np
from scipy.optimize import minimize
S3 = np.sqrt(3.0); P_beta = P_a = 4.0
PN = ['alpha', 'rX', 'b1', 'b2', 'b3', 'rb', 't1', 't2', 't3', 'tJ', 'sc2']
SUBS = [(), (0,), (1,), (2,), (0, 1), (0, 2), (1, 2), (0, 1, 2)]
CN = ['J', '1+J', '2+J', '3+J', '12+J', '13+J', '23+J', '123+J']

def dist(a, b): return np.sqrt(((a[:, None, :] - b[None, :, :]) ** 2).sum(-1))

class Setup:
    def __init__(s, seed, m):
        g = np.random.default_rng(seed); s.m = m
        s1 = np.c_[g.uniform(0, .75, 100), g.uniform(0, 1, 100)]; s2 = np.c_[g.uniform(.25, 1, 100), g.uniform(0, 1, 100)]
        cx = np.arange(.05, 1, .1); cy = np.arange(.30, .75, .1); q = np.array([-1 / 30, 0, 1 / 30])
        quad = np.array([[x + dx, y + dy] for x in cx for y in cy for dx in q for dy in q])
        s.sj = g.uniform(0, 1, (m, 2)); gg = np.linspace(.05, .95, 11); s.grid = np.array([[x, y] for x in gg for y in gg])
        Q = np.vstack([s1, s2, quad, s.sj]); s.D = dist(Q, Q); s.Dg = dist(s.grid, Q); s.Dgg = dist(s.grid, s.grid)
        s.n = 250 + m; s.sl = [slice(0, 100), slice(100, 200), slice(200, 250), slice(250, 250 + m)]
        s.H = np.eye(121) - 1 / 121
    def aggc(s, K):   # aggregate columns (latent points -> observations)
        return np.concatenate([K[:, :200], K[:, 200:650].reshape(K.shape[0], 50, 9).mean(2), K[:, 650:]], 1)
    def agg(s, K): return s.aggc(s.aggc(K).T).T
    def kbar(s, r, deriv=False):
        z = S3 * s.D / r; e = np.exp(-z); K = s.agg((1 + z) * e)
        return (K, s.agg(z * z * e)) if deriv else K
    def kg(s, r): z = S3 * s.Dg / r; return s.aggc((1 + z) * np.exp(-z))
    def kgg(s, r): z = S3 * s.Dgg / r; return (1 + z) * np.exp(-z)
    def idx(s, S, judge=True):
        i = [np.arange(s.sl[k].start, s.sl[k].stop) for k in S] + ([np.arange(250, s.n)] if judge else [])
        return np.concatenate(i)
    # ---- working model ----
    def V(s, th, common, grad=False):
        a, rX, b1, b2, b3, rb, t1, t2, t3, tJ, sc = np.exp(th); n = s.n; bs = [b1, b2, b3]; ts = [t1, t2, t3, tJ]
        KX, dKX = s.kbar(rX, True); Kb, dKb = s.kbar(rb, True)
        V = a * KX + P_beta; dV = [np.zeros((n, n)) for _ in range(11)] if grad else None
        for k in range(4):
            sl = s.sl[k]; V[sl, sl] += P_a; V[sl, sl][np.diag_indices(sl.stop - sl.start)] += 0
            ii = np.arange(sl.start, sl.stop); V[ii, ii] += ts[k] ** 2
            if grad: dV[6 + k][ii, ii] = 2 * ts[k] ** 2
            if k < 3:
                V[sl, sl] += bs[k] * Kb[sl, sl]
                if grad: dV[2 + k][sl, sl] = bs[k] * Kb[sl, sl]; dV[5][sl, sl] += bs[k] * dKb[sl, sl]
        if common:
            V[:250, :250] += sc * Kb[:250, :250]
            if grad: dV[10][:250, :250] = sc * Kb[:250, :250]; dV[5][:250, :250] += sc * dKb[:250, :250]
        if grad: dV[0] = a * KX; dV[1] = a * dKX
        return (V, dV) if grad else V
    def Cg(s, th): return np.exp(th[0]) * s.kg(np.exp(th[1])) + P_beta
    # ---- true law: B0 is 4x4 (index 3 = judge), th0 = [alpha,rX,rb,tau,tauJ] ----
    def V0(s, B0, alpha=1., rX=.3, rb=.3, tau=.2, tauJ=.3):
        V = alpha * s.kbar(rX) + P_beta; Kb = s.kbar(rb)
        for k in range(4):
            sl = s.sl[k]; V[sl, sl] += P_a; ii = np.arange(sl.start, sl.stop); V[ii, ii] += (tauJ if k == 3 else tau) ** 2
            for l in range(4):
                if B0[k, l] != 0: V[sl, s.sl[l]] += B0[k, l] * Kb[sl, s.sl[l]]
        return V, alpha * s.kg(rX) + P_beta, alpha * s.kgg(rX) + P_beta

FREE = lambda S, common: [0, 1] + [2 + k for k in S] + ([5] if (S or common) else []) + [6 + k for k in S] + [9] + ([10] if common else [])
TH_START = np.log([1., .3, .5, .5, .5, .3, .3, .3, .3, .3, .05])
LO = np.array([-6.] * 10 + [-12.]); HI = np.array([3.] * 11)

def fit(su, i, common, Smat=None, d=None, th_start=TH_START, free=None, maxiter=150):
    """ML (d given) or population KL (Smat given) for index set i. returns theta (full length 11)."""
    def f(x):
        th = th_start.copy(); th[free] = x; V, dV = su.V(th, common, True); V = V[np.ix_(i, i)]
        try: L = np.linalg.cholesky(V)
        except np.linalg.LinAlgError: return 1e12, np.zeros(len(free))
        Vi = np.linalg.inv(V); ld = 2 * np.log(np.diag(L)).sum()
        if d is not None: a = Vi @ d; val = .5 * (d @ a + ld); W = Vi - np.outer(a, a)
        else: M = Vi @ Smat; val = .5 * (np.trace(M) + ld); W = Vi - M @ Vi
        return val, np.array([.5 * (W * dV[j][np.ix_(i, i)]).sum() for j in free])
    o = minimize(f, th_start[free], jac=True, method='L-BFGS-B', bounds=list(zip(LO[free], HI[free])), options={'maxiter': maxiter})
    th = th_start.copy(); th[free] = o.x; return th, o.fun

def predict(su, th, i, common, d):
    """grid prediction (121) and LOO residuals at judge points (last m of i)."""
    V = su.V(th, common)[np.ix_(i, i)]; Vi = np.linalg.inv(V); g = Vi @ d; m = su.m
    return su.Cg(th)[:, i] @ g, g[-m:] / np.diag(Vi)[-m:]

def Bmat(bv, rho=None, r23=0.):
    bv = np.asarray(bv, float); k = len(bv); R = np.eye(4)
    if rho is not None: R[:k, :k] = rho; R[np.diag_indices(4)] = 1
    R[1, 2] = R[2, 1] = max(R[1, 2], r23); s = np.sqrt(np.r_[bv, np.zeros(4 - k)]); return R * np.outer(s, s)
LAWS = {'L1': Bmat([.25, .5, .5]), 'L2a': Bmat([.25, .5, .5], r23=.8), 'L2b': Bmat([.25, 2, 2], r23=.9), 'L2c': Bmat([.25, 8, 8], r23=.95),
        'L3': Bmat([.25, .5, .5], rho=.8), 'L3b': Bmat([1, 2, 2], rho=.9), 'L3bJ': Bmat([1, 2, 2, .5], rho=.9)}
LAWDESC = {'L1': 'independent biases (.25,.5,.5)', 'L2a': 'sources 2 and 3 share, corr .8', 'L2b': 'sources 2 and 3 share, corr .9, variance x4', 'L2c': 'sources 2 and 3 share, corr .95, variance x16',
           'L3': 'all share, corr .8', 'L3b': 'all share, corr .9, variances (1,2,2)', 'L3bJ': 'L3b, and the calibration data share the bias (variance .5, corr .9)'}
