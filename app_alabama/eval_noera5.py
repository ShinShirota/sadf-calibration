"""Sensitivity without ERA5: compare calibration only, Full (3 products), Full without ERA5, and combinations with
weights shared over days (squared-error criterion on LOO residuals). Station-cluster bootstrap SEs."""
import json, numpy as np, pandas as pd, stack as S
def w_shared(rJ, rF):
    den = ((rF - rJ) ** 2).sum(); return float(np.clip(-(rJ @ (rF - rJ)) / den, 0, 1))
cvd = {(o['day'], o['fold'], o['method']): o for o in json.load(open('cvday_2022.json'))}
sub = {(o['day'], o['fold'], o['method'], o['k']): o for o in json.load(open('cvsub_2022.json'))}
NE = {(o['day'], o['fold'], o['k']): o for o in json.load(open('noera5_2022.json'))}
REC = {}
for (day, fold, k), o in NE.items():
    if k == 0:
        T = []
        for m in ('Calibration only', 'Full'):
            d, te, tr, c, diag = S.build(day, fold, m); yj, mu, s2, pm, pv = S.loo_and_pred(d, np.array(cvd[(day, fold, m)]['theta']), diag); T.append((pm + c, yj - mu))
    else:
        T = [(np.array(x['pred']), np.array(x['yj']) - np.array(x['mu'])) for x in (sub[(day, fold, 'Calibration only', k)], sub[(day, fold, 'Full', k)])]
    T.append((np.array(o['pred']), np.array(o['yj']) - np.array(o['mu'])))
    REC[(k, day, fold)] = (o['test_ids'], np.array(o['obs']), T)
rows = []; WS = {}
for k in (0, 5, 8):
    for f in range(5):
        R = [v for (kk, d, ff), v in REC.items() if kk == k and ff == f]
        if not R: continue
        rJ = np.concatenate([v[2][0][1] for v in R]); WS[(k, f)] = (w_shared(rJ, np.concatenate([v[2][1][1] for v in R])), w_shared(rJ, np.concatenate([v[2][2][1] for v in R])))
        for ids, y, T in R:
            w1, w2 = WS[(k, f)]; P = {'cal': T[0][0], 'Full': T[1][0], 'Full-noERA5': T[2][0], 'comb(cal,Full)': w1 * T[1][0] + (1 - w1) * T[0][0], 'comb(cal,Full-noERA5)': w2 * T[2][0] + (1 - w2) * T[0][0]}
            for m, p in P.items(): rows += [(k, m, s, (p[i] - y[i]) ** 2) for i, s in enumerate(ids)]
D = pd.DataFrame(rows, columns=['k', 'm', 'id', 'se']); rng = np.random.default_rng(1); NUM = {}
for k in sorted(D.k.unique()):
    Dk = D[D.k == k]; ids = np.array(sorted(Dk.id.unique())); B = rng.integers(0, len(ids), (4000, len(ids))); G = Dk.groupby(['m', 'id']).se.agg(['sum', 'count'])
    def st(m): s = G.loc[m]['sum'].reindex(ids).values; n = G.loc[m]['count'].reindex(ids).values; return s.sum() / n.sum(), s[B].sum(1) / n[B].sum(1)
    f0, b0 = st('cal'); fF, bF = st('Full'); print(f'\n== k={k if k else "all"}   RMSE   dMSE vs cal [SE]   vs Full [SE]')
    for m in ['cal', 'Full', 'Full-noERA5', 'comb(cal,Full)', 'comb(cal,Full-noERA5)']:
        f, b = st(m); NUM[f'{k}|{m}'] = dict(rmse=float(np.sqrt(f)), dcal=float(f - f0), dcal_se=float((b - b0).std()), dfull=float(f - fF), dfull_se=float((b - bF).std()))
        print(f'{m:24s} {np.sqrt(f):.3f}  {f-f0:+.3f} [{(b-b0).std():.3f}]   {f-fF:+.3f} [{(b-bF).std():.3f}]')
    print('   shared weights (Full, Full-noERA5) by fold:', [tuple(round(x, 2) for x in WS[(k, f)]) for f in range(5) if (k, f) in WS])
json.dump(NUM, open('noera5_numbers.json', 'w'), indent=1)
