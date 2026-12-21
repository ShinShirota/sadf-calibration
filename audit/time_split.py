"""SADF_stage9: shared weight chosen from replicates (days) other than the one it is applied to.
usage: python3 time_split.py REGION_DIR TAG     (run once per region; REGION_DIR holds cvday_2022.json, cvsub_2022.json, stack.py, ...)
Variants (weight always from the leave-one-out residuals of the training stations, per fold):
  same   : all 73 days, applied to the same days (as in the paper so far)
  lodo   : for day t, all days except t
  block  : for day t, all days except t and the two analysed days before and after it (a 25-day window)
  past   : for day t, the analysed days before t (applied from the 11th day on)
  half   : first 36 days -> applied to the last 37; last 37 -> applied to the first 36"""
import os as _os; ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))) + '/'
import json, sys, pickle, os, numpy as np, pandas as pd
dd, tag = sys.argv[1], sys.argv[2]; sys.path.insert(0, dd); os.chdir(dd)
import stack as S
wres = lambda R: float(np.clip(-(R[:, 0] @ (R[:, 1] - R[:, 0])) / max(((R[:, 1] - R[:, 0]) ** 2).sum(), 1e-300), 0, 1))   # weight on Full
pk = f'{ROOT}audit/recs_{tag}.pkl'
if os.path.exists(pk): recs = pickle.load(open(pk, 'rb'))
else:
    recs = []; cvd = {(o['day'], o['fold'], o['method']): o for o in json.load(open('cvday_2022.json'))}
    for (day, fold, m), o in cvd.items():
        if m != 'Full': continue
        T = []
        for mm in ['Calibration only', 'Full']:
            d, te, tr, c, diag = S.build(day, fold, mm); yj, mu, s2, pm, pv = S.loo_and_pred(d, np.array(cvd[(day, fold, mm)]['theta']), diag); T.append((yj, mu, pm + c))
        recs.append((0, day, fold, o['test_ids'], np.array(o['obs']), np.array([T[0][2], T[1][2]]), np.array([t[0] - t[1] for t in T]).T))
    sub = {(o['day'], o['fold'], o['method'], o['k']): o for o in json.load(open('cvsub_2022.json'))}
    for (day, fold, m, k), o in sub.items():
        if m != 'Full': continue
        c = sub[(day, fold, 'Calibration only', k)]
        recs.append((k, day, fold, o['test_ids'], np.array(o['obs']), np.array([c['pred'], o['pred']]), np.array([np.array(t['yj']) - np.array(t['mu']) for t in (c, o)]).T))
    pickle.dump(recs, open(pk, 'wb'))
days = sorted({r[1] for r in recs}); pos = {d: i for i, d in enumerate(days)}; nd = len(days); out = {}; rng = np.random.default_rng(1)
for k in (0, 5, 8):
    rk = {(r[1], r[2]): r for r in recs if r[0] == k}; rows = []
    def wfrom(fold, keep): return wres(np.vstack([rk[(d, fold)][6] for d in keep if (d, fold) in rk]))
    for (day, fold), r in rk.items():
        t = pos[day]; W = {'cal': 0.0, 'Full': 1.0, 'same': wfrom(fold, days), 'lodo': wfrom(fold, [d for d in days if d != day]),
                           'block': wfrom(fold, [d for d in days if abs(pos[d] - t) > 2]), 'perday': wres(r[6])}
        if t >= 10: W['past'] = wfrom(fold, days[:t])
        W['half'] = wfrom(fold, days[:36]) if t >= 36 else wfrom(fold, days[36:])
        for nm, w in W.items():
            for i, s in enumerate(r[3]): rows.append((nm, s, t, w, ((1 - w) * r[5][0, i] + w * r[5][1, i] - r[4][i]) ** 2))
    D = pd.DataFrame(rows, columns=['m', 'id', 't', 'w', 'se']); ids = np.array(sorted(D.id.unique())); B = rng.integers(0, len(ids), (4000, len(ids)))
    def st(m, sel=None):
        d = D[D.m == m] if sel is None else D[(D.m == m) & sel]; g = d.groupby('id').se.agg(['sum', 'count']).reindex(ids).fillna(0)
        s, n = g['sum'].values, g['count'].values; return s.sum() / n.sum(), s[B].sum(1) / n[B].sum(1)
    print(f'\n== {tag} k={k or "all"}')
    for nm, sel in [('all days', None), ('days 11-73', D.t >= 10)]:
        f0, b0 = st('cal', sel); fF, bF = st('Full', sel); print(f'  [{nm}] cal {np.sqrt(f0):.3f} Full {np.sqrt(fF):.3f}')
        for m in (['perday', 'same', 'lodo', 'block', 'half'] if sel is None else ['same', 'past']):
            f, b = st(m, sel); ww = D[(D.m == m)] if sel is None else D[(D.m == m) & sel]
            out[f'{k}|{nm}|{m}'] = dict(rmse=float(np.sqrt(f)), dcal=float(f - f0), dcal_se=float((b - b0).std()), dfull=float(f - fF), dfull_se=float((b - bF).std()), wmin=float(ww.w.min()), wmax=float(ww.w.max()), cal=float(np.sqrt(f0)), full=float(np.sqrt(fF)))
            print(f'    {m:7s} RMSE {np.sqrt(f):.3f}  dMSE vs cal {f-f0:+.3f} [{(b-b0).std():.3f}]  vs Full {f-fF:+.3f} [{(b-bF).std():.3f}]  w range {ww.w.min():.2f}-{ww.w.max():.2f}')
json.dump(out, open(f'{ROOT}audit/time_split_{tag}.json', 'w'), indent=1)
