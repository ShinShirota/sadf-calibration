"""Compare regression kriging with calibration only, Full and combinations with weights shared over days (squared-error criterion on
LOO residuals, each model on its own centring). Station-cluster bootstrap SEs."""
import json, numpy as np, pandas as pd
import stack as S
from scipy.optimize import minimize
def w_shared(Rs):
    R = np.vstack(Rs); C = R.shape[1]
    o = minimize(lambda w: ((R @ w) ** 2).sum(), np.full(C, 1 / C), method='SLSQP', bounds=[(0, 1)] * C, constraints=[{'type': 'eq', 'fun': lambda w: w.sum() - 1}])
    w = np.clip(o.x, 0, 1); return w / w.sum()
REC = {}   # (k, day, fold, method) -> (test_ids, obs, pred, residuals)
cvd = {(o['day'], o['fold'], o['method']): o for o in json.load(open('cvday_2022.json'))}
for (day, fold, m), o in cvd.items():
    if m not in ('Calibration only', 'Full'): continue
    d, te, tr, c, diag = S.build(day, fold, m); yj, mu, s2, pm, pv = S.loo_and_pred(d, np.array(o['theta']), diag)
    REC[(0, day, fold, m)] = (o['test_ids'], np.array(o['obs']), pm + c, yj - mu)
for o in json.load(open('cvsub_2022.json')):
    if o['method'] in ('Calibration only', 'Full'): REC[(o['k'], o['day'], o['fold'], o['method'])] = (o['test_ids'], np.array(o['obs']), np.array(o['pred']), np.array(o['yj']) - np.array(o['mu']))
for o in json.load(open('rk_2022.json')): REC[(o['k'], o['day'], o['fold'], o['method'])] = (o['test_ids'], np.array(o['obs']), np.array(o['pred']), np.array(o['yj']) - np.array(o['mu']))
COMB = {'comb(cal, Full)': ('Calibration only', 'Full'), 'comb(RK-all, Full)': ('RK-all', 'Full'), 'comb(cal, RK-all, Full)': ('Calibration only', 'RK-all', 'Full')}
rows = []; NUM = {}; Wout = {}
for k in (0, 5, 8):
    keys = sorted({(kk[1], kk[2]) for kk in REC if kk[0] == k})
    for nm, cs in COMB.items():
        for f in range(5):
            w = w_shared([np.array([REC[(k, dd, ff, c)][3] for c in cs]).T for dd, ff in keys if ff == f]); Wout[(k, nm, f)] = w
    for dd, ff in keys:
        ids, y, _, _ = REC[(k, dd, ff, 'Full')]
        for m in ('Calibration only', 'RK-ERA5-Land', 'RK-all', 'Full'):
            p = REC[(k, dd, ff, m)][2]; rows += [(k, m, s, (p[i] - y[i]) ** 2) for i, s in enumerate(ids)]
        for nm, cs in COMB.items():
            p = sum(w * REC[(k, dd, ff, c)][2] for w, c in zip(Wout[(k, nm, ff)], cs)); rows += [(k, nm, s, (p[i] - y[i]) ** 2) for i, s in enumerate(ids)]
D = pd.DataFrame(rows, columns=['k', 'm', 'id', 'se']); rng = np.random.default_rng(1)
for k in (0, 5, 8):
    Dk = D[D.k == k]; ids = np.array(sorted(Dk.id.unique())); B = rng.integers(0, len(ids), (4000, len(ids))); G = Dk.groupby(['m', 'id']).se.agg(['sum', 'count'])
    def st(m): s = G.loc[m]['sum'].reindex(ids).values; n = G.loc[m]['count'].reindex(ids).values; return s.sum() / n.sum(), s[B].sum(1) / n[B].sum(1)
    f0, b0 = st('Calibration only'); fr, br = st('RK-all'); fc, bc = st('comb(cal, Full)'); fF, bF = st('Full')
    print(f'\n== k={k if k else "all"}        RMSE   dMSE vs cal [SE]   vs RK-all [SE]   vs comb(cal,Full) [SE]')
    for m in ['Calibration only', 'RK-ERA5-Land', 'RK-all', 'Full', 'comb(cal, Full)', 'comb(RK-all, Full)', 'comb(cal, RK-all, Full)']:
        f, b = st(m); NUM[f'{k}|{m}'] = dict(rmse=float(np.sqrt(f)), dcal=float(f - f0), dcal_se=float((b - b0).std()), drk=float(f - fr), drk_se=float((b - br).std()), dfull=float(f - fF), dfull_se=float((b - bF).std()), dcomb=float(f - fc), dcomb_se=float((b - bc).std()))
        print(f'{m:24s} {np.sqrt(f):.3f}  {f-f0:+.3f} [{(b-b0).std():.3f}]   {f-fr:+.3f} [{(b-br).std():.3f}]   {f-fc:+.3f} [{(b-bc).std():.3f}]')
    for nm in COMB: print(f'   shared weights {nm}: mean over folds', np.round(np.mean([Wout[(k, nm, f)] for f in range(5)], 0), 2))
json.dump(NUM, open('rk_numbers.json', 'w'), indent=1)
