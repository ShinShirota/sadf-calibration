"""SADF_stage13: application without calibration data. The three reanalyses are the only data; the reference stations are used for validation only.
Step A (perday): the Full model fitted to each day separately (no stations).
Step B (shared): (alpha_t, rX_t) per day; r_b, tau_k and B shared over the analysed days; objective = sum of daily negative log likelihoods + LKJ(2) penalty on B. Resumable.
Step C (pred): predictions of the station values from the products under A and B.
usage: python3 nocal_real.py REGION_DIR TAG perday | shared [MAXFUN] | pred"""
import os as _os; ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))) + '/'
import numpy as np, pandas as pd, json, sys, time, os
dd, tag, step = sys.argv[1], sys.argv[2], sys.argv[3]; sys.path.insert(0, dd); os.chdir(dd)
from multiprocessing import Pool
from scipy.optimize import minimize
import realfit as rf, cvday, stack
K = 3; NAMES = cvday.METHODS['Full'][0]; OUT = ROOT + 'stage13/'
_C = {}
def build(day):
    if day in _C: return _C[day]
    ref, meta, P = cvday.load(); r = meta.merge(ref[ref.date == day][['id', 'tmax']], on='id', how='inner').reset_index(drop=True); obs = []
    for kk, nm in enumerate(NAMES):
        for q in P[(P['product'] == nm) & (P.date == day)].itertuples():
            pts = np.array([[q.lat + a, q.lon + b] for a, b in cvday.QUAD[nm]]); obs.append({'src': kk, 'pts': rf.proj(pts[:, 0], pts[:, 1]), 'elev': q.dem / 1000, 'y': q.tmax})
    c = float(np.mean([o['y'] for o in obs]))
    for o in obs: o['y'] -= c
    _C[day] = (rf.Data(obs, K, rf.proj(r.lat.values, r.lon.values), r.elev_m.values / 1000), r, c); return _C[day]
def perday(day):
    d, r, c = build(day); t0 = time.time(); th, f = rf.fit(d, False, eta=2.0); return {'day': day, 'theta': th.tolist(), 'fun': float(f), 'sec': round(time.time() - t0, 1)}
def nll_day(args):
    day, th = args; d, r, c = build(day); V, dV = rf.cov(d, th, False, True)
    try: Lc = np.linalg.cholesky(V)
    except np.linalg.LinAlgError: return None
    Vi = np.linalg.inv(V); al = Vi @ d.y; Wm = Vi - np.outer(al, al); return .5 * (d.y @ al) + np.log(np.diag(Lc)).sum(), np.array([.5 * (Wm * Dm).sum() for Dm in dV])
def obj(x, days, pool):
    T = len(days); loc = x[:2 * T].reshape(T, 2); sh = x[2 * T:]; g = np.zeros_like(x); val = 0.
    for t, o in enumerate(pool.map(nll_day, [(dy, np.r_[loc[t], sh]) for t, dy in enumerate(days)])):
        if o is None: return 1e12, np.zeros_like(x)
        val += o[0]; g[2 * t:2 * t + 2] = o[1][:2]; g[2 * T:] += o[1][2:]
    th = np.r_[loc[0], sh]; val += rf.pen(th, K, False, 2.0)
    for q in range(4 + K, len(th)):
        e = np.zeros(len(th)); e[q] = 1e-6; g[2 * T + q - 2] += (rf.pen(th + e, K, False, 2.0) - rf.pen(th - e, K, False, 2.0)) / 2e-6
    return val, g
if __name__ == '__main__':
    days = list(cvday.DAYS); fA = f'{OUT}perday_{tag}.json'; fB = f'{OUT}shared_{tag}.json'
    if step == 'perday':
        res = json.load(open(fA)) if os.path.exists(fA) else []; done = {o['day'] for o in res}; t0 = time.time()
        with Pool(2) as p:
            for o in p.imap_unordered(perday, [d_ for d_ in days if d_ not in done]):
                res.append(o); json.dump(res, open(fA, 'w'))
                if time.time() - t0 > 500: break
        print(tag, 'perday', len(res), 'of', len(days), round(time.time() - t0), 's')
    if step == 'shared':
        maxfun = int(sys.argv[4]) if len(sys.argv) > 4 else 60; A = {o['day']: np.array(o['theta']) for o in json.load(open(fA))}; TH = np.array([A[d_] for d_ in days]); st = json.load(open(fB)) if os.path.exists(fB) else None
        x0 = np.array(st['x']) if st else np.r_[TH[:, :2].ravel(), np.median(TH[:, 2:], 0)]; b = rf.bounds(build(days[0])[0], False); bounds = [b[0], b[1]] * len(days) + b[2:]; t0 = time.time()
        with Pool(2) as p:
            f0 = st['fun0'] if st else float(obj(x0, days, p)[0]); o = minimize(obj, x0, args=(days, p), jac=True, method='L-BFGS-B', bounds=bounds, options={'maxfun': maxfun, 'maxiter': 10000})
        conv = bool(o.success) and 'LIMIT' not in str(o.message).upper() and 'MAX' not in str(o.message).upper(); nfev = (st['nfev'] if st else 0) + int(o.nfev)
        json.dump({'days': days, 'x': o.x.tolist(), 'fun': float(o.fun), 'fun0': f0, 'converged': conv, 'message': str(o.message), 'nfev': nfev}, open(fB, 'w'))
        print(tag, 'shared: fun', round(o.fun, 2), 'from', round(f0, 2), 'conv', conv, str(o.message)[:45], 'nfev', nfev, round(time.time() - t0), 's')
    if step == 'pred':
        A = {o['day']: np.array(o['theta']) for o in json.load(open(fA))}; st = json.load(open(fB)) if os.path.exists(fB) else None; rows = []
        for t, day in enumerate(days):
            d, r, c = build(day); P = {'perday': stack.loo_and_pred(d, A[day], False)[3] + c}
            if st: P['shared'] = stack.loo_and_pred(d, np.r_[np.array(st['x'])[2 * t:2 * t + 2], np.array(st['x'])[2 * len(days):]], False)[3] + c
            for i, s in enumerate(r.itertuples()): rows.append({'day': day, 'id': s.id, 'obs': s.tmax, **{k: float(v[i]) for k, v in P.items()}})
        pd.DataFrame(rows).to_csv(f'{OUT}pred_{tag}.csv', index=False); print(tag, 'pred rows', len(rows))
