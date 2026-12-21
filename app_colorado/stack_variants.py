"""Stacking variants for (calibration only, Full) on the daily data, k = all stations (0), 5, 8.
Each model's LOO terms are on its own centring; densities use own (yj, mu, s2); mean stacking uses LOO residuals r = yj - mu.
Variants: density / mean, weights per day / weights pooled over days within a fold (training stations fixed within a fold)."""
import json, numpy as np, pandas as pd
from scipy.stats import norm
from scipy.optimize import minimize
import stack as S
from stack import stack_w
def stack_res(R):
    C = R.shape[1]; o = minimize(lambda w: ((R @ w) ** 2).sum(), np.full(C, 1 / C), method='SLSQP', bounds=[(0, 1)] * C,
                                 constraints=[{'type': 'eq', 'fun': lambda w: w.sum() - 1}]); w = np.clip(o.x, 0, 1); return w / w.sum()
recs = []   # (k, day, fold, test_ids, y, P(2 x n), dens L (m x 2), resid R (m x 2))
cvd = {(o['day'], o['fold'], o['method']): o for o in json.load(open('cvday_2022.json'))}
for (day, fold, m), o in cvd.items():
    if m != 'Full': continue
    T = []
    for mm in ['Calibration only', 'Full']:
        d, te, tr, c, diag = S.build(day, fold, mm); yj, mu, s2, pm, pv = S.loo_and_pred(d, np.array(cvd[(day, fold, mm)]['theta']), diag); T.append((yj, mu, s2, pm + c))
    recs.append((0, day, fold, o['test_ids'], np.array(o['obs']), np.array([T[0][3], T[1][3]]),
                 np.array([norm.pdf(t[0], t[1], np.sqrt(t[2])) for t in T]).T, np.array([t[0] - t[1] for t in T]).T))
sub = {(o['day'], o['fold'], o['method'], o['k']): o for o in json.load(open('cvsub_2022.json'))}
for (day, fold, m, k), o in sub.items():
    if m != 'Full': continue
    c = sub[(day, fold, 'Calibration only', k)]; T = [c, o]
    recs.append((k, day, fold, o['test_ids'], np.array(o['obs']), np.array([c['pred'], o['pred']]),
                 np.array([norm.pdf(np.array(t['yj']), np.array(t['mu']), np.sqrt(t['s2'])) for t in T]).T, np.array([np.array(t['yj']) - np.array(t['mu']) for t in T]).T))
# pooled weights per (k, fold)
pool = {}
for k in (0, 5, 8):
    for f in range(5):
        rr = [r for r in recs if r[0] == k and r[2] == f]
        Lall = np.vstack([r[6] for r in rr]); Rall = np.vstack([r[7] for r in rr])
        pool[(k, f)] = (stack_w(Lall), stack_res(Rall))
rows = []; W = []
for (day, fold, m), o in cvd.items():
    if m in ('ERA5 + cal', 'ERA5-Land + cal', 'MERRA-2 + cal', 'Diag'):
        for i, s in enumerate(o['test_ids']): rows.append((0, m, s, (o['pred'][i] - o['obs'][i]) ** 2))
for (day, fold, m, k), o in sub.items():
    if m in ('ERA5 + cal', 'Diag'):
        for i, s in enumerate(o['test_ids']): rows.append((k, m, s, (o['pred'][i] - o['obs'][i]) ** 2))
for k, day, fold, ids, y, P, L, R in recs:
    wd, wm = stack_w(L), stack_res(R); pd_, pm_ = pool[(k, fold)]
    for nm, w in [('cal', np.array([1, 0])), ('Full', np.array([0, 1])), ('dens/day', wd), ('mean/day', wm), ('dens/pooled', pd_), ('mean/pooled', pm_)]:
        for i, s in enumerate(ids): rows.append((k, nm, s, (w @ P[:, i] - y[i]) ** 2))
        W.append((k, nm, w[1]))
D = pd.DataFrame(rows, columns=['k', 'm', 'id', 'se']); Wd = pd.DataFrame(W, columns=['k', 'm', 'wF'])
rng = np.random.default_rng(1); NUM = {}
for k in (0, 5, 8):
    Dk = D[D.k == k]; ids = np.array(sorted(Dk.id.unique())); B = rng.integers(0, len(ids), (4000, len(ids)))
    G = Dk.groupby(['m', 'id']).se.agg(['sum', 'count'])
    def st(m): s = G.loc[m]['sum'].reindex(ids).values; n = G.loc[m]['count'].reindex(ids).values; return s.sum() / n.sum(), s[B].sum(1) / n[B].sum(1)
    f0, b0 = st('cal'); fF, bF = st('Full'); print(f'\n== k={k if k else "all (about 15)"}')
    for m in ['cal', 'ERA5 + cal', 'ERA5-Land + cal', 'MERRA-2 + cal', 'Diag', 'Full', 'dens/day', 'mean/day', 'dens/pooled', 'mean/pooled']:
        if m not in G.index.get_level_values(0): continue
        f, b = st(m); NUM[f'{k}|{m}'] = dict(rmse=float(np.sqrt(f)), dcal=float(f - f0), dcal_se=float((b - b0).std()), dfull=float(f - fF), dfull_se=float((b - bF).std()), wF=float(Wd[(Wd.k == k) & (Wd.m == m)].wF.mean()) if m in Wd.m.values else None)
        print(f'{m:12s} RMSE {np.sqrt(f):.3f}  dMSE vs cal {f-f0:+.3f} [{(b-b0).std():.3f}]  vs Full {f-fF:+.3f} [{(b-bF).std():.3f}]  mean w(Full) {Wd[(Wd.k==k)&(Wd.m==m)].wF.mean():.2f}')
json.dump(NUM, open('real_numbers.json', 'w'), indent=1)
json.dump({f'{k}_{f}': [list(map(float, v[0])), list(map(float, v[1]))] for (k, f), v in pool.items()}, open('pooled_weights.json', 'w'), indent=1)
