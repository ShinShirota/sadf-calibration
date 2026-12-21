"""Combination of the calibration data alone with fusion of MERRA-2 only (no ERA5-based product), all training stations, shared weight.
usage: python3 merra_only.py REGION_DIR TAG"""
import os as _os; ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))) + '/'
import json, sys, os, numpy as np, pandas as pd
dd, tag = sys.argv[1], sys.argv[2]; sys.path.insert(0, dd); os.chdir(dd)
import stack as S
wres = lambda R: float(np.clip(-(R[:, 0] @ (R[:, 1] - R[:, 0])) / max(((R[:, 1] - R[:, 0]) ** 2).sum(), 1e-300), 0, 1))
cvd = {(o['day'], o['fold'], o['method']): o for o in json.load(open('cvday_2022.json'))}; recs = {}
for (day, fold, m), o in cvd.items():
    if m != 'MERRA-2 + cal': continue
    T = []
    for mm in ['Calibration only', 'MERRA-2 + cal']:
        d, te, tr, c, diag = S.build(day, fold, mm); yj, mu, s2, pm, pv = S.loo_and_pred(d, np.array(cvd[(day, fold, mm)]['theta']), diag); T.append((yj, mu, pm + c))
    assert np.allclose(T[1][2], o['pred'], atol=1e-4), (day, fold, np.abs(T[1][2] - np.array(o['pred'])).max())
    recs[(day, fold)] = (o['test_ids'], np.array(o['obs']), np.array([T[0][2], T[1][2]]), np.array([t[0] - t[1] for t in T]).T)
days = sorted({k[0] for k in recs}); rows = []
for (day, fold), r in recs.items():
    W = {'cal': 0., 'MERRA-2 + cal': 1., 'shared': wres(np.vstack([recs[(d, fold)][3] for d in days if (d, fold) in recs])), 'lodo': wres(np.vstack([recs[(d, fold)][3] for d in days if d != day and (d, fold) in recs]))}
    for nm, w in W.items():
        for i, s in enumerate(r[0]): rows.append((nm, s, w, ((1 - w) * r[2][0, i] + w * r[2][1, i] - r[1][i]) ** 2))
D = pd.DataFrame(rows, columns=['m', 'id', 'w', 'se']); ids = np.array(sorted(D.id.unique())); rng = np.random.default_rng(1); B = rng.integers(0, len(ids), (4000, len(ids))); out = {}
def st(m): g = D[D.m == m].groupby('id').se.agg(['sum', 'count']).reindex(ids); s, n = g['sum'].values, g['count'].values; return s.sum() / n.sum(), s[B].sum(1) / n[B].sum(1)
f0, b0 = st('cal')
for m in ['cal', 'MERRA-2 + cal', 'shared', 'lodo']:
    f, b = st(m); w = D[D.m == m].w; out[m] = dict(rmse=float(np.sqrt(f)), dcal=float(f - f0), dcal_se=float((b - b0).std()), wmin=float(w.min()), wmax=float(w.max()))
    print(f'{tag} {m:14s} RMSE {np.sqrt(f):.3f} dMSE vs cal {f-f0:+.3f} [{(b-b0).std():.3f}] w {w.min():.2f}-{w.max():.2f}')
json.dump(out, open(f'{ROOT}audit/merra_only_{tag}.json', 'w'), indent=1)
