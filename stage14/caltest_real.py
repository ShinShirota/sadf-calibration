"""SADF_stage14: can the reference stations be used as calibration data? Likelihood-ratio test in the application.
H0: stations are calibration data (Full with K = 3 products): J = a_J + X + eta.
H1: stations are a fourth source with its own bias field: unrestricted 4 x 4 bias covariance (H0 is the case in which its last row and column are zero).
(alpha_t, rX_t) per day; r_b, error SDs and the bias covariance shared over the analysed days; maximum likelihood (no penalty). LR = 2 (nll_H0 - nll_H1).
ANOM = 1: the mean over the analysed days is subtracted at every cell and station first, which removes bias that persists over days.
usage: python3 caltest_real.py REGION_DIR TAG H0|H1 ANOM EXCLUDE(ids, comma separated, or -) [MAXFUN]"""
import os as _os; ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))) + '/'
import numpy as np, pandas as pd, json, sys, time, os
dd, tag, model, anom, excl = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4] == '1', [] if sys.argv[5] == '-' else sys.argv[5].split(',')
sys.path.insert(0, dd); os.chdir(dd)
from multiprocessing import Pool
from scipy.optimize import minimize
import realfit as rf, cvday
NAMES = cvday.METHODS['Full'][0]; K = 3 if model == 'H0' else 4; OUT = ROOT + 'stage14/'; key = f"{tag}_a{int(anom)}_{'x' + '_'.join(excl) if excl else 'all'}"
_D = None
def data():
    global _D
    if _D is None:
        ref, meta, P = cvday.load(); days = list(cvday.DAYS); ref = ref[ref.date.isin(days) & ~ref.id.isin(excl)].copy(); P = P[P.date.isin(days)].copy()
        if anom: ref['tmax'] -= ref.groupby('id').tmax.transform('mean'); P['tmax'] -= P.groupby(['product', 'lat', 'lon']).tmax.transform('mean')
        _D = {}
        for day in days:
            r = meta.merge(ref[ref.date == day][['id', 'tmax']], on='id', how='inner'); obs = []
            for kk, nm in enumerate(NAMES):
                for q in P[(P['product'] == nm) & (P.date == day)].itertuples():
                    pts = np.array([[q.lat + a, q.lon + b] for a, b in cvday.QUAD[nm]]); obs.append({'src': kk, 'pts': rf.proj(pts[:, 0], pts[:, 1]), 'elev': q.dem / 1000, 'y': q.tmax})
            obs += [{'src': 3, 'pts': rf.proj([a.lat], [a.lon]), 'elev': a.elev_m / 1000, 'y': a.tmax} for a in r.itertuples()]
            c = float(np.mean([o['y'] for o in obs]))
            for o in obs: o['y'] -= c
            _D[day] = rf.Data(obs, K)
    return _D
def nll_day(args):
    day, th = args; d = data()[day]; V, dV = rf.cov(d, th, False, True)
    try: Lc = np.linalg.cholesky(V)
    except np.linalg.LinAlgError: return None
    Vi = np.linalg.inv(V); al = Vi @ d.y; Wm = Vi - np.outer(al, al); return .5 * (d.y @ al) + np.log(np.diag(Lc)).sum(), np.array([.5 * (Wm * Dm).sum() for Dm in dV])
def obj(x, days, pool):
    T = len(days); loc = x[:2 * T].reshape(T, 2); sh = x[2 * T:]; g = np.zeros_like(x); val = 0.
    for t, o in enumerate(pool.map(nll_day, [(dy, np.r_[loc[t], sh]) for t, dy in enumerate(days)])):
        if o is None: return 1e12, np.zeros_like(x)
        val += o[0]; g[2 * t:2 * t + 2] = o[1][:2]; g[2 * T:] += o[1][2:]
    return val, g
if __name__ == '__main__':
    maxfun = int(sys.argv[6]) if len(sys.argv) > 6 else 200; days = list(cvday.DAYS); T = len(days); f = f'{OUT}{key}_{model}.json'; st = json.load(open(f)) if os.path.exists(f) else None
    if st: x0 = np.array(st['x'])
    elif model == 'H0':
        A = {o['day']: np.array(o['theta']) for o in json.load(open(f'{ROOT}stage13/perday_{tag}.json'))}; TH = np.array([A[d_] for d_ in days]); sh = np.median(TH[:, 2:], 0); sh[4] = np.log(.5); x0 = np.r_[TH[:, :2].ravel(), sh]
    else:
        h0 = np.array(json.load(open(f'{OUT}{key}_H0.json'))['x']); sh = h0[2 * T:]; x0 = np.r_[h0[:2 * T], sh[0], sh[1:4], sh[4], 0., sh[5:11], 0., 0., 0., np.log(.05)]      # r_b, tau_1..3, tau_4 (stations), unused slot, L (4 x 4)
    b = rf.bounds(data()[days[0]], False); bounds = [b[0], b[1]] * T + b[2:]; t0 = time.time()
    with Pool(2) as p:
        f0 = st['fun0'] if st else float(obj(x0, days, p)[0]); o = minimize(obj, x0, args=(days, p), jac=True, method='L-BFGS-B', bounds=bounds, options={'maxfun': maxfun, 'maxiter': 10000, 'ftol': 1e-10})
    conv = bool(o.success) and 'LIMIT' not in str(o.message).upper() and 'MAX' not in str(o.message).upper(); nfev = (st['nfev'] if st else 0) + int(o.nfev)
    json.dump({'key': key, 'model': model, 'days': days, 'x': o.x.tolist(), 'fun': float(o.fun), 'fun0': f0, 'converged': conv, 'message': str(o.message), 'nfev': nfev, 'n_obs': int(sum(d.n for d in data().values()))}, open(f, 'w'))
    print(key, model, 'fun', round(o.fun, 3), 'from', round(f0, 2), 'conv', conv, str(o.message)[:40], 'nfev', nfev, round(time.time() - t0), 's', flush=True)
