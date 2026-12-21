"""Predictive intervals that account for parameter uncertainty by a Laplace approximation:
theta ~ N(theta_hat, H^{-1}), H = Hessian of the penalized negative log-likelihood at theta_hat (finite differences of the analytic
gradient), restricted to the box of the optimizer. The predictive distribution at a test station is the mixture over S draws of the
Gaussian conditional distributions. Done for calibration only and Full; the combination uses the same shared weights as before
(pooled_weights.json) and mixes the two predictive mixtures.
usage: python3 laplace_pi.py out.json K"""
import os as _os; ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))) + '/'
import numpy as np, json, sys, os, time
from multiprocessing import Pool
import realfit as rf, cvday, cvsub, stack as S
NS = 60
def nll_grad(d, th, diag, eta=2.0):
    K = d.K; V, dV = rf.cov(d, th, diag, True); Vi = np.linalg.inv(V); al = Vi @ d.y; Wm = Vi - np.outer(al, al)
    g = np.array([.5 * (Wm * D).sum() for D in dV])
    if not diag:
        for q in range(4 + K, len(th)):
            e = np.zeros(len(th)); e[q] = 1e-6; g[q] += (rf.pen(th + e, K, diag, eta) - rf.pen(th - e, K, diag, eta)) / 2e-6
    return g
def pred(d, th, diag):
    K = d.K; V = rf.cov(d, th, diag); Q = np.linalg.inv(V); Qy = Q @ d.y; a, rX = np.exp(th[:2]); tJ = np.exp(th[3 + K])
    z = rf.S3 * d.Dp / rX; kp = (1 + z) * np.exp(-z)
    C = a * kp @ d.A.T + rf.P_BETA + rf.P_GAMMA * np.outer(d.pe, d.elev) + rf.P_A * (d.src[None, :] == K)
    return C @ Qy, a + rf.P_BETA + rf.P_GAMMA * d.pe ** 2 + rf.P_A + tJ ** 2 - np.einsum('ij,jk,ik->i', C, Q, C)
def draws(d, th, diag, rng, h=1e-4):
    p = len(th); H = np.zeros((p, p))
    for j in range(p):
        e = np.zeros(p); e[j] = h; H[:, j] = (nll_grad(d, th + e, diag) - nll_grad(d, th - e, diag)) / (2 * h)
    H = .5 * (H + H.T); ev, U = np.linalg.eigh(H); ev = np.maximum(ev, 1e-2)       # guard against flat or negative directions
    Sig = (U / ev) @ U.T; lo, hi = np.array(rf.bounds(d, diag)).T
    X = rng.multivariate_normal(th, Sig, size=NS); return np.clip(X, lo, hi), np.sqrt(np.diag(Sig))
def job(args):
    day, fold, k = args; rng = np.random.default_rng(hash((day, fold, k)) % 2 ** 32); out = {}
    for meth in ('Calibration only', 'Full'):
        if k == 0:
            d, te, tr, c, diag = S.build(day, fold, meth); th = np.array(cvsub_full0[(day, fold, meth)])
        else:
            cvsub_keep = cvsub.keep_ids
            o = SUB[(day, fold, meth, k)]; d, te, tr, c, diag = build_sub(day, fold, meth, k); th = np.array(o['theta'])
        X, sd = draws(d, th, diag, rng); M = []; Vv = []
        for t in X: m, v = pred(d, t, diag); M.append(m + c); Vv.append(np.maximum(v, 1e-6))
        out[meth] = (np.array(M), np.array(Vv), sd.tolist())
    return {'day': day, 'fold': fold, 'k': k, 'test_ids': te.id.tolist(), 'obs': te.tmax.tolist(),
            'mJ': out['Calibration only'][0].tolist(), 'vJ': out['Calibration only'][1].tolist(), 'mF': out['Full'][0].tolist(), 'vF': out['Full'][1].tolist(),
            'sdJ': out['Calibration only'][2], 'sdF': out['Full'][2]}
def build_sub(day, fold, meth, k):
    """rebuild the data of cvsub.job for (day, fold, meth, k)"""
    import realfit as rf
    ref, meta, P = cvday.load(); names, typ = cvday.METHODS[meth]; diag = typ == 'diag'; K = len(names)
    r = meta.merge(ref[ref.date == day][['id', 'tmax']], on='id', how='inner').reset_index(drop=True)
    te = r[r.id.isin(set(meta.id[cvday.folds(meta)[fold]]))]; tr = r[r.id.isin(cvsub.keep_ids(meta, fold, k))]; obs = []
    for kk, nm in enumerate(names):
        for q in P[(P['product'] == nm) & (P.date == day)].itertuples():
            pts = np.array([[q.lat + a, q.lon + b] for a, b in cvday.QUAD[nm]]); obs.append({'src': kk, 'pts': rf.proj(pts[:, 0], pts[:, 1]), 'elev': q.dem / 1000, 'y': q.tmax})
    obs += [{'src': K, 'pts': rf.proj([a.lat], [a.lon]), 'elev': a.elev_m / 1000, 'y': a.tmax} for a in tr.itertuples()]
    c = float(np.mean([o['y'] for o in obs]))
    for o in obs: o['y'] -= c
    return rf.Data(obs, K, rf.proj(te.lat.values, te.lon.values), te.elev_m.values / 1000), te, tr, c, diag
cvsub_full0 = {(o['day'], o['fold'], o['method']): o['theta'] for o in json.load(open(ROOT + 'app_colorado/cvday_2022.json')) if o['method'] in ('Calibration only', 'Full')}
SUB = {(o['day'], o['fold'], o['method'], o['k']): o for o in json.load(open(ROOT + 'app_colorado/cvsub_2022.json')) if o['method'] in ('Calibration only', 'Full')}
if __name__ == '__main__':
    k = int(sys.argv[2]); res = json.load(open(sys.argv[1])) if os.path.exists(sys.argv[1]) else []
    done = {(o['day'], o['fold'], o['k']) for o in res}; jobs = [(d, f, k) for d in cvday.DAYS for f in range(5) if (d, f, k) not in done]
    t0 = time.time()
    with Pool(2) as p:
        for i, o in enumerate(p.imap_unordered(job, jobs, chunksize=2)):
            if o is not None: res.append(o)
            if i % 20 == 0: json.dump(res, open(sys.argv[1], 'w'))
            if time.time() - t0 > 540: break
    json.dump(res, open(sys.argv[1], 'w')); print(k, len([o for o in res if o['k'] == k]), 'of 365')
