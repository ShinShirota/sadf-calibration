"""Regression kriging baseline: station data with product values as covariates,
  J(s) = beta0 + gamma e(s) + sum_k beta_k Ytilde_k(s) + xi(s) + eta,  xi ~ GP(0, alpha k(.; rX)),
where Ytilde_k(s) is product k interpolated to s by inverse-distance weighting of the 4 nearest cells (centred by the daily mean
of the product over its cells). beta0, gamma, beta_k have independent normal priors (variances 100) and are integrated out;
(alpha, rX, tau_J) are estimated per day by maximum likelihood, as for the calibration-data-only predictor.
Same folds and station subsets as cvday.py / cvsub.py. Stores predictions, predictive variances and LOO terms.
usage: python3 rk.py out.json K(0|5|8) COVS(ERA5-Land|all)"""
import numpy as np, json, sys, os, time
from multiprocessing import Pool
import realfit as rf, cvday, cvsub
P_COV = 100.0
def idw(P, nm, day, lat, lon):
    p = P[(P['product'] == nm) & (P.date == day)]; c = rf.proj(p.lat.values, p.lon.values); s = rf.proj(lat, lon)
    D = np.sqrt(((s[:, None] - c[None]) ** 2).sum(-1)); idx = np.argsort(D, 1)[:, :4]; d = np.take_along_axis(D, idx, 1)
    w = 1 / np.maximum(d, 1e-6) ** 2; v = p.tmax.values[idx]; return (w * v).sum(1) / w.sum(1) - p.tmax.mean()
def job(args):
    day, fold, k, covs = args; ref, meta, P = cvday.load(); names = ['ERA5-Land'] if covs == 'ERA5-Land' else ['ERA5', 'ERA5-Land', 'MERRA-2']
    r = meta.merge(ref[ref.date == day][['id', 'tmax']], on='id', how='inner').reset_index(drop=True)
    test_ids = set(meta.id[cvday.folds(meta)[fold]]); te = r[r.id.isin(test_ids)]
    tr = r[~r.id.isin(test_ids)] if k == 0 else r[r.id.isin(cvsub.keep_ids(meta, fold, k))]
    if len(te) == 0 or len(tr) < 3: return None
    obs = [{'src': 0, 'pts': rf.proj([a.lat], [a.lon]), 'elev': a.elev_m / 1000, 'y': a.tmax} for a in tr.itertuples()]
    c = float(tr.tmax.mean())
    for o in obs: o['y'] -= c
    d = rf.Data(obs, 0, rf.proj(te.lat.values, te.lon.values), te.elev_m.values / 1000)
    Xtr = np.array([idw(P, nm, day, tr.lat.values, tr.lon.values) for nm in names]).T; Xte = np.array([idw(P, nm, day, te.lat.values, te.lon.values) for nm in names]).T
    d.M = d.M + P_COV * Xtr @ Xtr.T
    t0 = time.time(); th, fv = rf.fit(d, True, starts=[rf.th_start(d, True)])
    a, rX = np.exp(th[:2]); tJ = np.exp(th[3]); V = rf.cov(d, th, True); Q = np.linalg.inv(V); Qy = Q @ d.y
    z = rf.S3 * d.Dp / rX; kp = (1 + z) * np.exp(-z)
    C = a * kp @ d.A.T + rf.P_BETA + rf.P_GAMMA * np.outer(d.pe, d.elev) + rf.P_A + P_COV * Xte @ Xtr.T
    pm = C @ Qy; pv = a + rf.P_BETA + rf.P_GAMMA * d.pe ** 2 + rf.P_A + P_COV * (Xte ** 2).sum(1) + tJ ** 2 - np.einsum('ij,jk,ik->i', C, Q, C)
    mu = d.y - Qy / np.diag(Q); s2 = 1 / np.diag(Q)
    return {'day': day, 'fold': fold, 'k': k, 'method': f'RK-{covs}', 'test_ids': te.id.tolist(), 'obs': te.tmax.tolist(), 'pred': (pm + c).tolist(),
            'pv': pv.tolist(), 'yj': d.y.tolist(), 'mu': mu.tolist(), 's2': s2.tolist(), 'theta': th.tolist(), 'sec': round(time.time() - t0, 2)}
if __name__ == '__main__':
    k = int(sys.argv[2]); covs = sys.argv[3]
    res = json.load(open(sys.argv[1])) if os.path.exists(sys.argv[1]) else []
    done = {(o['day'], o['fold'], o['k'], o['method']) for o in res}
    jobs = [(dd, f, k, covs) for dd in cvday.DAYS for f in range(5) if (dd, f, k, f'RK-{covs}') not in done]
    with Pool(2) as p:
        for i, o in enumerate(p.imap_unordered(job, jobs, chunksize=5)):
            if o is not None: res.append(o)
            if i % 50 == 0: json.dump(res, open(sys.argv[1], 'w'))
    json.dump(res, open(sys.argv[1], 'w')); print(k, covs, len(res))
