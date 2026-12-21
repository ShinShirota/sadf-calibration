"""Stacking / selection over candidate models, per day, using leave-one-out predictive densities of the training calibration data.
For a Gaussian marginal y ~ N(0, V) (offsets integrated out), with Q = V^{-1}:
  J_j | y_{-j} ~ N( J_j - (Q y)_j / Q_jj , 1 / Q_jj )  (hyperparameters held at the estimate from all training data).
Stacking weights w (simplex) maximize sum_j log sum_m w_m N(J_j; mu_{m,-j}, s2_{m,-j}).
Uses the fitted theta stored in cvday_2022.json; test stations are never used to form weights."""
import os as _os; ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))) + '/'
import json, sys, numpy as np, pandas as pd
from scipy.optimize import minimize
from scipy.stats import norm
import realfit as rf, cvday
S3 = np.sqrt(3.0)
def build(day, fold, meth):
    ref, meta, P = cvday.load(); names, typ = cvday.METHODS[meth]; K = len(names)
    r = meta.merge(ref[ref.date == day][['id', 'tmax']], on='id', how='inner').reset_index(drop=True)
    test_ids = set(meta.id[cvday.folds(meta)[fold]]); te = r[r.id.isin(test_ids)]; tr = r[~r.id.isin(test_ids)]
    obs = []
    for k, nm in enumerate(names):
        for q in P[(P['product'] == nm) & (P.date == day)].itertuples():
            pts = np.array([[q.lat + a, q.lon + b] for a, b in cvday.QUAD[nm]])
            obs.append({'src': k, 'pts': rf.proj(pts[:, 0], pts[:, 1]), 'elev': q.dem / 1000, 'y': q.tmax})
    obs += [{'src': K, 'pts': rf.proj([a.lat], [a.lon]), 'elev': a.elev_m / 1000, 'y': a.tmax} for a in tr.itertuples()]
    c = float(np.mean([o['y'] for o in obs]))
    for o in obs: o['y'] -= c
    d = rf.Data(obs, K, rf.proj(te.lat.values, te.lon.values), te.elev_m.values / 1000)
    return d, te, tr, c, typ == 'diag'
def loo_and_pred(d, th, diag):
    K = d.K; V = rf.cov(d, th, diag); Q = np.linalg.inv(V); Qy = Q @ d.y; j = np.where(d.src == K)[0]
    mu = d.y[j] - Qy[j] / Q[j, j]; s2 = 1 / Q[j, j]
    a, rX = np.exp(th[:2]); tJ = np.exp(th[3 + K]); z = S3 * d.Dp / rX; kp = (1 + z) * np.exp(-z)
    C = a * kp @ d.A.T + rf.P_BETA + rf.P_GAMMA * np.outer(d.pe, d.elev) + rf.P_A * (d.src[None, :] == K)
    pm = C @ Qy; pv = a + rf.P_BETA + rf.P_GAMMA * d.pe ** 2 + rf.P_A + tJ ** 2 - np.einsum('ij,jk,ik->i', C, Q, C)
    return d.y[j], mu, s2, pm, pv
def stack_w(L):
    """L: n x M matrix of LOO predictive densities; returns simplex weights maximizing sum log(L w)"""
    M = L.shape[1]
    f = lambda v: -np.log(L @ (np.exp(v - v.max()) / np.exp(v - v.max()).sum()) + 1e-300).sum()
    o = minimize(f, np.zeros(M), method='BFGS'); w = np.exp(o.x - o.x.max()); return w / w.sum()
if __name__ == '__main__':
    R = json.load(open(ROOT + 'app_colorado/cvday_2022.json')); idx = {(o['day'], o['fold'], o['method']): o for o in R}
    meths = list(cvday.METHODS); out = []
    for day in cvday.DAYS:
        for fold in range(5):
            if (day, fold, 'Full') not in idx: continue
            Ls, PM, PV = [], [], []
            for m in meths:
                o = idx[(day, fold, m)]; d, te, tr, c, diag = build(day, fold, m)
                yj, mu, s2, pm, pv = loo_and_pred(d, np.array(o['theta']), diag)
                assert np.allclose(pm + c, o['pred'], atol=1e-6)
                Ls.append(norm.pdf(yj, mu, np.sqrt(s2))); PM.append(pm + c); PV.append(pv)
            L = np.array(Ls).T; PM = np.array(PM); PV = np.array(PV)
            w = stack_w(L); sel = int(np.argmax(np.log(L).sum(0)))
            # subset stacking: Calibration only vs Full
            i0, iF = meths.index('Calibration only'), meths.index('Full'); w2 = stack_w(L[:, [i0, iF]])
            out.append({'day': day, 'fold': fold, 'test_ids': te.id.tolist(), 'obs': te.tmax.tolist(),
                        'pm': PM.tolist(), 'pv': PV.tolist(), 'w': w.tolist(), 'sel': sel, 'w2': w2.tolist(),
                        'loo_lpd': np.log(L).sum(0).tolist(), 'n_cal': len(yj)})
        print(day, flush=True)
    json.dump({'methods': meths, 'res': out}, open(ROOT + 'app_colorado/stack_2022.json', 'w'))
